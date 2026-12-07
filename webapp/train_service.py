# -*- coding: utf-8 -*-
"""
一键训练服务：网页上传训练集 zip -> 抽关键点 -> 切窗 -> 训练 LSTM -> 替换权重。

训练集 zip 约定（两种都支持）：
    trainset.zip
      ├── fall/   *.mp4      摔倒视频
      └── adl/    *.mp4      日常活动视频
或文件名里含 fall / adl（如 fall-01.mp4、adl-01.mp4）。
两类都必须有，否则无法训练二分类器。

云端注意：
  - 全程后台线程执行，不阻塞 HTTP 请求；同一时刻只允许一个训练任务。
  - 解压做了"路径穿越"防护，避免恶意 zip 写到项目外。
  - 抽训练特征时【不做】关键点时序补全、也不做坐标归一化，
    必须与推理端的输入口径一致（否则训练/推理特征分布不一致，模型会失效）。
  - 支持「停止训练」：协作式取消（threading.Event），在视频/帧/epoch 边界安全退出，
    绝不替换线上权重；已抽好的关键点 CSV 保留在任务目录里备查。
"""
import os
import sys
import time
import shutil
import zipfile
import threading
import traceback
import argparse
import contextlib
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.extract_keypoints import process_videos, VIDEO_EXT
from data.prepare_dataset import prepare as prepare_dataset, label_from_path
from model.train_lstm import train as train_model
from core.config import load_config
from core.pose_detector import PoseDetector
from core.cancel import Cancelled, check

ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_VIDEOS = 300          # 防止一次上传把云端 CPU 打满
MAX_UNCOMPRESSED = 2 * 1024 ** 3   # 解压后总大小上限 2GB

# 权重启用闸门：小样本 / 少轮次很容易训出"永远预测不摔倒"的废模型（召回=0、F1=0）。
# 这种权重若被直接替换掉现有好权重，系统就会从"能检出"变成"完全检不出"。
# 要求验证集 F1 ≥ 0.30 且召回 > 0 才允许启用；不达标则保留原权重，新权重仍留在任务目录里备查。
MIN_F1_TO_ACTIVATE = 0.30


class _Tee:
    """把训练脚本的 print 同时送到前端日志与控制台（单训练任务下使用）。

    on_video：可选回调。抽关键点阶段每处理完一个视频，process_videos 会打印一行
    "-> xxx.mp4 提取 N 帧"，用它驱动前端进度条 —— 否则上百个视频时进度会
    长时间停在 12%，用户会以为卡死。
    """

    def __init__(self, job, orig, on_video=None):
        self.job = job
        self.orig = orig
        self.on_video = on_video
        self.n_videos = 0

    def write(self, s):
        if s and s.strip():
            text = s.rstrip()
            self.job.log(text)
            if self.on_video and "->" in text and "提取" in text:
                self.n_videos += 1
                try:
                    self.on_video(self.n_videos)
                except Exception:
                    pass
        return self.orig.write(s)

    def flush(self):
        return self.orig.flush()


class TrainJob:
    def __init__(self, jid, filename, epochs, hidden):
        self.id = jid
        self.filename = filename
        self.epochs = epochs
        self.hidden = hidden
        self.status = "queued"        # queued/running/done/failed/cancelled
        self.stage = "排队中"
        self.progress = 0
        self.logs = []
        self.metrics = None
        self.error = None
        self.activated = None         # None=未到启用阶段 / True=已替换 / False=指标不达标保留原权重
        self.created_at = time.time()
        self.finished_at = None
        self.lock = threading.Lock()

        # 取消信号（协作式，不强杀线程）：点「停止训练」只置位 Event，
        # 由耗时循环在视频/帧/epoch 边界自己退出，避免写出半截 CSV 或半截权重。
        self.cancel_event = threading.Event()
        self.cancel_requested = False

    def log(self, msg):
        with self.lock:
            self.logs.append(f"[{datetime.now():%H:%M:%S}] {msg}")
            if len(self.logs) > 400:      # 只留最近 400 行
                self.logs = self.logs[-400:]

    def set(self, stage, progress):
        with self.lock:
            self.stage = stage
            self.progress = int(progress)

    def request_cancel(self):
        """发出停止信号。返回 False 表示任务已结束，无需停止。

        只改状态文字，不改 status：后台线程还在收尾，_busy 仍为 True，
        这期间用户点「开始训练」会被正确拒绝（409），不会并发跑两个任务。
        """
        with self.lock:
            if self.status not in ("queued", "running"):
                return False
            self.cancel_requested = True
        self.cancel_event.set()
        self.log("[停止] 收到停止请求，正在等待当前步骤安全收尾…")
        with self.lock:
            self.stage = "正在停止训练…（等待当前步骤收尾）"
        return True

    def to_dict(self):
        with self.lock:
            return {
                "id": self.id, "filename": self.filename,
                "status": self.status, "stage": self.stage,
                "progress": self.progress, "logs": list(self.logs[-120:]),
                "metrics": self.metrics, "error": self.error,
                "activated": self.activated, "min_f1": MIN_F1_TO_ACTIVATE,
                "epochs": self.epochs, "hidden": self.hidden,
                "cancel_requested": self.cancel_requested,
            }


def _safe_extract(zf: zipfile.ZipFile, dest: str):
    """解压并防 ZipSlip：任何成员都不能写到 dest 之外。"""
    dest_real = os.path.realpath(dest)
    total = 0
    for info in zf.infolist():
        name = info.filename
        if os.path.isabs(name) or ".." in name.replace("\\", "/").split("/"):
            raise ValueError(f"压缩包含非法路径: {name}")
        target = os.path.realpath(os.path.join(dest, name))
        if target != dest_real and not target.startswith(dest_real + os.sep):
            raise ValueError(f"压缩包含越界路径: {name}")
        total += info.file_size
        if total > MAX_UNCOMPRESSED:
            raise ValueError("压缩包解压后超过 2GB 上限，请分批上传")
    os.makedirs(dest, exist_ok=True)
    zf.extractall(dest)


def _collect_videos(root: str):
    """列出所有视频，并统计能被 label_from_path 识别的摔倒/日常数量。"""
    files = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if os.path.splitext(fn)[1].lower() in ALLOWED_VIDEO_EXT:
                files.append(os.path.join(dp, fn))
    files.sort()
    if not files:
        raise ValueError("压缩包里没找到视频文件（支持 mp4/avi/mov/mkv/webm）")
    if len(files) > MAX_VIDEOS:
        raise ValueError(f"视频数 {len(files)} 超过上限 {MAX_VIDEOS}，请分批上传")
    n_fall = n_adl = n_unknown = 0
    for p in files:
        lab = label_from_path(os.path.relpath(p, root))
        if lab == 1:
            n_fall += 1
        elif lab == 0:
            n_adl += 1
        else:
            n_unknown += 1
    if n_fall == 0 or n_adl == 0:
        raise ValueError(
            f"训练集必须同时包含摔倒和日常两类（当前 fall={n_fall}, adl={n_adl}, "
            f"无法判标签={n_unknown}）。请把摔倒视频放进 fall/ 目录、"
            f"日常视频放进 adl/ 目录，或让文件名包含 fall / adl。")
    return files, n_fall, n_adl, n_unknown


class TrainService:
    def __init__(self, cfg, on_complete=None):
        self.cfg = cfg
        self.on_complete = on_complete     # 训练成功后回调（用于让会话重新加载权重）
        self.jobs = {}
        self.lock = threading.Lock()
        self._busy = False
        self.root = os.path.join(cfg.abs_results_dir, "webtrain")
        os.makedirs(self.root, exist_ok=True)

    @property
    def busy(self):
        with self.lock:
            return self._busy

    def start(self, zip_path: str, filename: str, epochs: int = 50,
              hidden: int = 64) -> str:
        with self.lock:
            if self._busy:
                raise RuntimeError("已有训练任务在运行，请等它结束")
            self._busy = True
        jid = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(int(time.time() * 1000) % 1000)
        job = TrainJob(jid, filename, epochs, hidden)
        self.jobs[jid] = job
        th = threading.Thread(target=self._run, args=(job, zip_path), daemon=True)
        th.start()
        return jid

    def status(self, jid: str):
        job = self.jobs.get(jid)
        return job.to_dict() if job else None

    def cancel(self, job_id: str = None):
        """停止当前（或指定）训练任务。

        只发信号、不杀线程：后台线程会在下一个安全边界抛 Cancelled，
        走"已停止"分支收尾 —— 不备份、不替换权重、不重载在线会话。
        """
        with self.lock:
            if job_id:
                job = self.jobs.get(job_id)
            else:
                job = list(self.jobs.values())[-1] if self.jobs else None
        if job is None:
            return {"ok": False, "message": "没有可停止的训练任务"}
        if not job.request_cancel():
            return {"ok": False, "status": job.status,
                    "message": f"任务 {job.id} 已结束（{job.status}），无需停止"}
        return {"ok": True, "job": job.id,
                "message": "已发出停止信号，等待当前步骤安全收尾；线上权重不会被替换"}

    def latest(self):
        with self.lock:
            if not self.jobs:
                return None
            return list(self.jobs.values())[-1].to_dict()

    def _run(self, job: TrainJob, zip_path: str):
        work = os.path.join(self.root, job.id)
        try:
            job.status = "running"
            check(job.cancel_event)          # 排队期间就被点了停止
            job.set("解压并校验训练集", 5)
            os.makedirs(work, exist_ok=True)
            videos_dir = os.path.join(work, "videos")
            with zipfile.ZipFile(zip_path, "r") as zf:
                _safe_extract(zf, videos_dir)
            check(job.cancel_event)          # 解压可能耗时几十秒
            files, n_fall, n_adl, n_unknown = _collect_videos(videos_dir)
            job.log(f"训练集: 共 {len(files)} 个视频 | 摔倒 {n_fall} | 日常 {n_adl} | 无法判标签 {n_unknown}")
            check(job.cancel_event)

            # ---- 1) 抽关键点（训练数据用真实检测结果，不做时序补全）----
            total = len(files)
            job.set(f"YOLOv8-pose 抽取关键点 (0/{total})", 12)

            def on_video(done, total=total):
                # 取消期间别让逐视频进度把「正在停止」阶段文字覆盖回去
                if job.cancel_event.is_set():
                    return
                # 12% → 60% 分配给最耗时的抽帧阶段，让进度条持续可见
                job.set(f"YOLOv8-pose 抽取关键点 ({done}/{total})",
                        12 + int(48 * min(1.0, done / max(1, total))))

            detector = PoseDetector(self.cfg.abs_pose_model,
                                    device=self.cfg.resolved_device(),
                                    smooth_keypoints=False)
            kp_dir = os.path.join(work, "keypoints")
            with contextlib.redirect_stdout(_Tee(job, sys.stdout, on_video=on_video)):
                n = process_videos(detector, videos_dir, kp_dir, every=1, vis=False,
                                   cancel_event=job.cancel_event)
            job.log(f"关键点抽取完成，处理 {n} 个视频")
            if n == 0:
                raise ValueError("没有成功抽到任何关键点，请检查视频能否正常解码")
            check(job.cancel_event)
            job.set("切窗构造训练样本", 62)

            # ---- 2) 切窗（normalize=False，必须与推理端一致）----
            npz = os.path.join(work, "dataset.npz")
            with contextlib.redirect_stdout(_Tee(job, sys.stdout)):
                info = prepare_dataset([kp_dir], npz, 30, 15,
                                      val_ratio=0.2, normalize=False)
            job.log(f"样本: 训练 {info['n_train']} / 验证 {info['n_val']}，视频 {info['n_videos']}")
            if info["n_train"] < 20:
                raise ValueError("可用训练样本太少（<20），请上传更多或更长的视频")
            check(job.cancel_event)

            # ---- 3) 训练 LSTM ----
            job.set("训练 LSTM", 70)
            new_weight = os.path.join(work, "lstm_new.pt")
            args = argparse.Namespace(
                data=npz, out=new_weight, epochs=job.epochs, batch=64, lr=1e-3,
                hidden=job.hidden, patience=50, class_weight=False,
                augment=False, scheduler=False, seed=42, stride=15)
            with contextlib.redirect_stdout(_Tee(job, sys.stdout)):
                metrics = train_model(args, cancel_event=job.cancel_event)
            job.metrics = {k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                           for k, v in metrics.items()}
            job.log(f"训练完成: F1={metrics['f1']:.4f} 精确率={metrics['precision']:.4f} "
                    f"召回={metrics['recall']:.4f} FPR={metrics['fpr']:.4f}")
            check(job.cancel_event)

            # ---- 4) 质量闸门 + 备份旧权重并替换 ----
            f1 = float(metrics.get("f1", 0.0) or 0.0)
            recall = float(metrics.get("recall", 0.0) or 0.0)
            if f1 < MIN_F1_TO_ACTIVATE or recall <= 0:
                # 不替换！否则一次失误的训练就会把线上"能检出"的模型换成"永远不报"的模型。
                job.activated = False
                job.log(f"[保护] 新模型 F1={f1:.4f}、召回={recall:.4f} 不达标 "
                        f"（要求 F1≥{MIN_F1_TO_ACTIVATE:.2f} 且召回>0），已保留原权重。")
                job.log(f"[保护] 新权重未启用，但文件保留在: {new_weight}")
                job.log("[保护] 建议：增加视频数量/时长、把训练轮数调到 50 以上、隐藏层维度用 64。")
                job.set("完成 · 新权重未启用（指标不达标）", 100)
                job.status = "done"
                return

            job.set("备份旧权重并启用新权重", 95)
            # 最后一道闸门：一旦进入备份/替换就不可逆，所以动手前必须再确认没被取消。
            check(job.cancel_event)
            target = self.cfg.abs_lstm_weights
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.exists(target):
                bak = target.replace(".pt", f".bak.{job.id}.pt")
                shutil.copy2(target, bak)
                job.log(f"旧权重已备份: {os.path.basename(bak)}")
            # 原子替换：先写同目录下的临时文件，再 os.replace 一次性换名。
            # 直接 copy2 覆盖目标时，如果恰好在拷贝中途被强杀/断电，
            # 线上权重会变成半截文件，下次启动加载失败、整个推理服务 500。
            tmp_target = target + f".tmp.{job.id}"
            shutil.copy2(new_weight, tmp_target)
            os.replace(tmp_target, target)
            job.log(f"新权重已启用: {os.path.basename(target)}（原子替换）")
            job.activated = True

            job.set("完成", 100)
            job.status = "done"
            if self.on_complete:
                try:
                    self.on_complete()
                except Exception:
                    traceback.print_exc()
        except Cancelled:
            # 用户主动停止：不是错误，不写 error、不打印 traceback。
            # 关键保证：绝不备份/替换线上权重、绝不重载在线推理会话。
            job.status = "cancelled"
            job.activated = False
            job.set("已停止 · 线上权重未改动", job.progress)
            job.log("[已停止] 训练已安全终止：未备份、未替换线上权重、未重载在线会话。")
            job.log(f"[已停止] 中间产物保留在: {work}")
            job.log("[已停止] 已抽好的关键点 CSV 仍可用于排查；上传的 zip 临时文件会删除。")
            print(f"[训练] 任务 {job.id} 已被用户停止。")
        except Exception as e:
            job.error = f"{type(e).__name__}: {e}"
            job.status = "failed"
            job.log(f"[失败] {job.error}")
            traceback.print_exc()
        finally:
            job.finished_at = time.time()
            with self.lock:
                self._busy = False      # 收尾完成后才允许提交下一个训练任务
            # 清理上传的 zip 临时文件（正常结束/失败/取消都会走到这里）
            try:
                if os.path.exists(zip_path):
                    os.remove(zip_path)
            except Exception:
                pass
