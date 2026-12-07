# -*- coding: utf-8 -*-
"""
服务统一入口（本地 / 腾讯云 CVM 都用这个）。

启动网页控制台：
    python serve.py --host 0.0.0.0 --port 8000
然后浏览器打开 http://服务器IP:8000

说明：
  - 真正的实现在 webapp/app.py，本文件只是一个薄入口，方便沿用原来的启动命令。
  - 旧版接口 /upload（上传整段视频返回报告）和 /health 依然保留，
    内部由 webapp 兼容路由提供，老脚本无需改动。
  - 云端 headless：后端不打开窗口、不访问摄像头；摄像头画面由浏览器采集后逐帧上传。
  - 上云务必设置访问口令：
        Windows:  set FALLDET_TOKEN=你的口令
        Linux  :  export FALLDET_TOKEN=你的口令
    设置后所有 /api/* 请求都要带请求头 X-Auth-Token: 你的口令。

测试：
    curl http://localhost:8000/health
    curl -H "X-Auth-Token: 你的口令" -F "video=@test.mp4" http://localhost:8000/upload
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import load_config
from webapp.app import create_app, AUTH_TOKEN


def main():
    ap = argparse.ArgumentParser(description="摔倒检测网页端 / 云端服务")
    ap.add_argument("--config", default=None, help="指定 config.yaml 路径")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    app = create_app(cfg, args.config)

    print("=" * 62)
    print("  摔倒检测网页端已启动")
    print(f"  访问地址 : http://{args.host}:{args.port}")
    print(f"  推理设备 : {cfg.resolved_device()}")
    print(f"  姿态模型 : {os.path.basename(cfg.abs_pose_model)}")
    print(f"  LSTM权重 : {'已就绪' if os.path.exists(cfg.abs_lstm_weights) else '缺失(仅几何兜底)'}")
    print(f"  API 鉴权 : {'已开启 FALLDET_TOKEN' if AUTH_TOKEN else '未开启(仅建议本地开发)'}")
    print("  兼容接口 : /health, /upload")
    print("=" * 62)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
