# -*- coding: utf-8 -*-
"""
数据准备第 1 步：用 YOLOv8-pose 把视频/图片逐帧提取为关键点 CSV。

输出格式（每个视频一个 csv）：
    frame, k0_nose_x, k0_nose_y, k0_nose_c, ... , k16_right_ankle_c
共 1 + 17*3 = 52 列。检测不到人时该帧全部填 0。

既可当模块 import（process_videos），也可当命令行用：
    python data/extract_keypoints.py --src ../datasets/UR_Fall/videos \
        --dst ../datasets/UR_Fall/keypoints --device 0
    python data/extract_keypoints.py --src 某视频.mp4 --dst out --vis   # 顺便输出带骨架的视频

依赖：ultralytics, opencv-python, pandas, pyyaml（已在 requirements.txt）

取消支持：
    网页端「一键训练」会传入 cancel_event（threading.Event）。
    每处理完一个视频、以及每个视频的每一帧都检查一次，用户点「停止训练」
    时最多再跑一帧就安全退出；命令行不传该参数，行为与原来完全一致。
"""
import os
import csv
import argparse
import sys

# 让脚本既能被 `python data/extract_keypoints.py` 直接运行，也能被 import：
# 把项目根目录加入模块搜索路径，保证 `import core` 能找到。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.pose_detector import PoseDetector, COCO_KPTS
from core.cancel import check

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
            (8, 10), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (5, 6)]


def header():
    cols = ["frame"]
    for i, nm in enumerate(COCO_KPTS):
        cols += [f"k{i}_{nm}_x", f"k{i}_{nm}_y", f"k{i}_{nm}_c"]
    return cols


def draw(frame, kpts, W=3, color=(0, 200, 255), pcolor=(0, 0, 255)):
    import cv2
    pts = [(kpts[j, 0] * frame.shape[1], kpts[j, 1] * frame.shape[0], kpts[j, 2]) for j in range(17)]
    for a, b in SKELETON:
        pa, pb = pts[a], pts[b]
        if pa[2] > 0.3 and pb[2] > 0.3 and pa[0] > 0 and pb[0] > 0:
            cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, W)
    for p in pts:
        if p[2] > 0.3 and p[0] > 0:
            cv2.circle(frame, (int(p[0]), int(p[1])), 4, pcolor, -1)
    return frame


def process_videos(detector, src, dst, every=1, vis=False, cancel_event=None):
    """批量提取。src 可为单个视频文件或目录。返回处理文件数。

    cancel_event：可选取消信号。置位后在下一个视频/下一帧边界抛 Cancelled，
    由上层（webapp/train_service.py）按"用户已停止"收尾。
    """
    import cv2
    if os.path.isfile(src):
        files = [src]
    else:
        files = []
        for dp, dn, fn in os.walk(src):
            for f in fn:
                if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                    files.append(os.path.join(dp, f))
        files.sort()

    if not files:
        print(f"在 {src} 下没有找到视频文件。")
        return 0

    vis_dir = os.path.join(dst, "_vis") if vis else None
    os.makedirs(dst, exist_ok=True)
    count = 0
    for p in files:
        # 视频边界检查：189 个视频时，用户点停止后最多再处理完当前这一个
        check(cancel_event)
        rel = os.path.relpath(p, src if os.path.isdir(src) else os.path.dirname(src))
        out_csv = os.path.join(dst, os.path.splitext(rel)[0] + ".csv")
        n = _process_one(detector, p, out_csv, every, vis, vis_dir,
                         cancel_event=cancel_event)
        count += 1
        print(f"  -> {os.path.basename(p):<30} 提取 {n} 帧 -> {out_csv}")
    print(f"\n完成，共处理 {count} 个视频。输出目录: {dst}")
    return count


def _process_one(detector, path, out_csv, every, vis, vis_dir, cancel_event=None):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"   [跳过] 无法打开: {path}")
        return 0
    rows = []
    idx = 0
    writer = None
    try:
        while True:
            # 帧边界检查：长视频（数百帧）也能在 1 帧内响应停止
            check(cancel_event)
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                det = detector.detect(frame)
                kpts = det["keypoints"]
                flat = [idx]
                for j in range(17):
                    flat += [float(kpts[j, 0]), float(kpts[j, 1]), float(kpts[j, 2])]
                rows.append(flat)
                if vis:
                    draw(frame, kpts)
                    if writer is None:
                        h, w = frame.shape[:2]
                        os.makedirs(vis_dir, exist_ok=True)
                        vp = os.path.join(vis_dir, os.path.basename(path))
                        writer = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
                    writer.write(frame)
            idx += 1
    finally:
        # 取消时也会走到这里，保证 VideoCapture / VideoWriter 被释放。
        # 注意：取消时 rows 不落盘，当前这个视频的 CSV 不会生成（本来也不会再被使用）。
        cap.release()
        if writer is not None:
            writer.release()
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header())
        w.writerows(rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description="YOLOv8-pose 关键点提取器")
    ap.add_argument("--src", required=True, help="视频文件或包含视频的目录")
    ap.add_argument("--dst", required=True, help="输出目录（每个视频一个 csv）")
    ap.add_argument("--weights", default=None, help="YOLOv8-pose 权重；默认用 config.yaml 里的配置")
    ap.add_argument("--device", default=None, help="GPU 用 0 / cuda，CPU 用 cpu；默认按 config 的 device")
    ap.add_argument("--every", type=int, default=1, help="每隔几帧抽 1 帧（默认 1）")
    ap.add_argument("--vis", action="store_true", help="同时输出带骨架叠加的视频")
    ap.add_argument("--config", default=None, help="配置文件路径（默认 config.yaml）")
    args = ap.parse_args()

    from core.config import load_config
    cfg = load_config(args.config)
    weights = args.weights or cfg.abs_pose_model
    device = args.device or cfg.resolved_device()

    try:
        detector = PoseDetector(weights, device=device)
    except ImportError as e:
        print("请先安装依赖: pip install -r requirements.txt")
        print(e)
        sys.exit(1)

    process_videos(detector, args.src, args.dst, every=args.every, vis=args.vis)


if __name__ == "__main__":
    main()
