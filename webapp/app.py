# -*- coding: utf-8 -*-
"""
网页端 Flask 应用。

云端 headless 设计：
  - 摄像头画面由浏览器 getUserMedia 采集，逐帧 JPEG 上传；
  - 视频文件由浏览器 <video> 播放并逐帧上传；
  - 后端只做纯计算，不依赖 PyQt5、不打开任何窗口、不访问本机摄像头。

鉴权（上云强烈建议开启）：
  设置环境变量 FALLDET_TOKEN=你的口令，则除首页/静态资源/健康检查外，
  所有 API 都要求请求头 X-Auth-Token 与之相同。不设置则不鉴权（本地开发用）。

运行：
    python webapp/app.py --port 8000
或：
    python serve.py --port 8000
"""
import os
import re
import sys
import time
import base64
import tempfile
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify, render_template

from core.config import load_config, PROJECT_ROOT
from core.notifier import get_notifier
from infer_cli import run_video
from webapp.runtime import SessionManager
from webapp.train_service import TrainService

AUTH_TOKEN = os.environ.get("FALLDET_TOKEN", "").strip()
MAX_UPLOAD = 1024 * 1024 * 1024     # 1GB：训练集 zip 常含上百个视频，512MB 会直接 413
                                    # 与 train_service.MAX_UNCOMPRESSED(2GB 解压上限) 保持层次
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

# 网页上允许修改的参数 + 合法范围（防止前端传脏数据把服务搞挂）
EDITABLE_NUM = {
    "fall_threshold": (0.05, 0.99),
    "alert_hold_seconds": (0.2, 30.0),
    "geo_tilt_thresh": (0.05, 0.95),
    "kpt_min_conf": (0.01, 0.90),
    "score_smooth": (0.0, 0.90),
}
EDITABLE_BOOL = {"kpt_smooth_enabled", "use_geometric", "geo_use_torso",
                 "geo_use_box_fallback"}


def _update_yaml(path: str, updates: dict):
    """就地改 config.yaml 的若干键，保留原有注释与排版。"""
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    for key, value in updates.items():
        text = ("true" if value else "false") if isinstance(value, bool) else str(value)
        done = False
        for i, line in enumerate(lines):
            m = re.match(r"^(\s*)(" + re.escape(key) + r")\s*:\s*([^#]*?)\s*(#.*)?$", line)
            if m:
                indent, comment = m.group(1), (m.group(4) or "")
                lines[i] = f"{indent}{key}: {text}"
                if comment:
                    lines[i] += "   " + comment
                lines[i] += "\n"
                done = True
                break
        if not done:
            lines.append(f"{key}: {text}\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(lines)


def create_app(cfg=None, config_path: str = None):
    cfg = cfg or load_config(config_path)
    config_path = config_path or os.path.join(PROJECT_ROOT, "config.yaml")
    state = {"cfg": cfg}
    manager = SessionManager(cfg)

    def _on_train_done():
        # 权重换新后，让所有在线会话重建分类器，立刻用上新模型
        state["cfg"] = load_config(config_path)
        manager.reload_all(state["cfg"])

    trainer = TrainService(cfg, on_complete=_on_train_done)

    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD

    @app.before_request
    def _auth():
        if not AUTH_TOKEN:
            return None
        if request.path in ("/", "/api/health", "/health") or request.path.startswith("/static/"):
            return None
        if (request.headers.get("X-Auth-Token") == AUTH_TOKEN
                or request.args.get("token") == AUTH_TOKEN):
            return None
        return jsonify({"error": "未授权：请设置请求头 X-Auth-Token"}), 401

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/health")
    @app.route("/health")          # 兼容旧版 serve.py 的健康检查路径
    def health():
        c = state["cfg"]
        return jsonify({
            "status": "ok",
            "device": c.resolved_device(),
            "lstm_ready": os.path.exists(c.abs_lstm_weights),
            "pose_model": os.path.basename(c.abs_pose_model),
            "auth_required": bool(AUTH_TOKEN),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    @app.route("/api/config", methods=["GET", "POST"])
    def api_config():
        if request.method == "GET":
            c = state["cfg"]
            params = {k: getattr(c, k) for k in list(EDITABLE_NUM) + list(EDITABLE_BOOL)}
            return jsonify({"params": params,
                            "pose_model": c.pose_model,
                            "lstm_ready": os.path.exists(c.abs_lstm_weights)})
        data = request.get_json(force=True, silent=True) or {}
        updates = {}
        for k, (lo, hi) in EDITABLE_NUM.items():
            if k in data:
                try:
                    v = float(data[k])
                except (TypeError, ValueError):
                    return jsonify({"error": f"{k} 必须是数字"}), 400
                if not (lo <= v <= hi):
                    return jsonify({"error": f"{k} 需在 {lo}~{hi} 之间"}), 400
                updates[k] = v
        for k in EDITABLE_BOOL:
            if k in data:
                updates[k] = bool(data[k])
        if not updates:
            return jsonify({"error": "没有可更新的参数"}), 400
        _update_yaml(config_path, updates)
        state["cfg"] = load_config(config_path)
        manager.reload_all(state["cfg"])
        return jsonify({"ok": True, "params": updates})

    @app.route("/api/reset", methods=["POST"])
    def api_reset():
        """点「开始」时调用：清空状态机/滑窗，重新开始一次检测。"""
        data = request.get_json(force=True, silent=True) or {}
        sid = data.get("sid", "")
        manager.get(sid, fresh=True)
        return jsonify({"ok": True})

    @app.route("/api/frame", methods=["POST"])
    def api_frame():
        """浏览器逐帧上传 JPEG，返回叠加骨架的画面 + 分数 / 状态 / 告警。"""
        data = request.get_json(force=True, silent=True) or {}
        sid = data.get("sid", "")
        img = data.get("image", "")
        if "," in img:
            img = img.split(",", 1)[1]
        if not img:
            return jsonify({"error": "缺少 image 字段"}), 400
        try:
            raw = base64.b64decode(img)
            t = data.get("t")
            t = float(t) if t is not None else None
            sess = manager.get(sid)
            out = sess.process_jpeg(raw, t=t)
            return jsonify(out)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({"error": f"推理失败: {type(e).__name__}: {e}"}), 500

    @app.route("/api/video/analyze", methods=["POST"])
    def api_video_analyze():
        """（可选）直接上传视频做整段离线分析，返回完整报告 JSON。"""
        if "video" not in request.files:
            return jsonify({"error": "缺少 video 字段"}), 400
        f = request.files["video"]
        ext = os.path.splitext(f.filename or "")[1].lower()
        if ext not in VIDEO_EXT:
            return jsonify({"error": f"不支持的视频格式 {ext}"}), 400
        tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
        f.save(tmp.name)
        tmp.close()
        try:
            result = run_video(state["cfg"], video_path=tmp.name,
                               source_type="video", save_frames=True, sound=False)
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            if os.path.exists(tmp.name):
                os.remove(tmp.name)

    # 兼容旧版 serve.py 的 /upload
    @app.route("/upload", methods=["POST"])
    def upload_compat():
        return api_video_analyze()

    @app.route("/api/train", methods=["POST"])
    def api_train():
        if trainer.busy:
            return jsonify({"error": "已有训练任务在运行，请等它结束"}), 409
        if "trainset" not in request.files:
            return jsonify({"error": "缺少 trainset 字段"}), 400
        f = request.files["trainset"]
        name = f.filename or ""
        if not name.lower().endswith(".zip"):
            return jsonify({"error": "训练集必须是 .zip 压缩包"}), 400
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False,
                                          dir=trainer.root)
        f.save(tmp.name)
        tmp.close()
        try:
            epochs = int(request.form.get("epochs", 50))
            hidden = int(request.form.get("hidden", 64))
            epochs = max(5, min(300, epochs))
            hidden = max(16, min(512, hidden))
            jid = trainer.start(tmp.name, name, epochs=epochs, hidden=hidden)
            return jsonify({"ok": True, "job": jid})
        except Exception as e:
            if os.path.exists(tmp.name):
                os.remove(tmp.name)
            return jsonify({"error": str(e)}), 400

    @app.route("/api/train/cancel", methods=["POST"])
    def api_train_cancel():
        """停止当前训练任务。

        只发取消信号，后台线程会在下一个安全边界自行收尾；这个接口立即返回，
        前端继续轮询 /api/train/status 等 status 变成 cancelled 即可。
        """
        data = request.get_json(force=True, silent=True) or {}
        return jsonify(trainer.cancel(data.get("job") or None))

    @app.route("/api/train/status")
    def api_train_status():
        jid = request.args.get("job")
        st = trainer.status(jid) if jid else trainer.latest()
        if st is None:
            return jsonify({"status": "none", "stage": "暂无训练任务", "progress": 0,
                            "logs": [], "metrics": None})
        return jsonify(st)

    @app.route("/api/notify/status")
    def api_notify_status():
        """微信推送通道状态：token 是否配置、成功/失败计数（不含 token 本身，只露后4位）。"""
        return jsonify(get_notifier(state["cfg"]).status())

    return app


def build_app():
    """无参工厂，供 gunicorn / systemd 使用：
        gunicorn -w 1 -b 0.0.0.0:8000 "webapp.app:build_app()"
    配置默认读项目根目录 config.yaml，鉴权读环境变量 FALLDET_TOKEN。
    """
    return create_app()


def main():
    ap = argparse.ArgumentParser(description="摔倒检测网页端服务")
    ap.add_argument("--config", default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    cfg = load_config(args.config)
    app = create_app(cfg, args.config)
    print(f"网页端已启动: http://{args.host}:{args.port}")
    print(f"设备: {cfg.resolved_device()}   LSTM 权重就绪: {os.path.exists(cfg.abs_lstm_weights)}")
    if AUTH_TOKEN:
        print("已开启 API 鉴权 (FALLDET_TOKEN)")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
