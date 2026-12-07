# -*- coding: utf-8 -*-
"""
无头(headless)推理入口 —— 云端部署主用，不创建任何 GUI 窗口。

对摄像头或视频文件跑「关键点 -> LSTM/几何 -> 状态机 -> 告警」，
输出：
  - results/alerts.log   （告警日志，Alerter 写）
  - results/results.json（本段推理结果：告警事件 + 可选每帧记录）

用法：
  python infer_cli.py --video 某视频.mp4
  python infer_cli.py --video 某视频.mp4 --config config.yaml --no-sound
  python infer_cli.py --source camera --camera-index 0   # 本地也可接摄像头

注意：云端 Linux 无显示器时，请使用 --video 处理上传/指定的视频文件。
"""
import os
import sys
import time
import json
import argparse

import numpy as np
import cv2

from core.config import load_config
from core.pose_detector import PoseDetector, body_centroid_y
from core.fall_classifier import FallClassifier
from core.state_machine import StateMachine
from core.alert import Alerter
from core.notifier import get_notifier


def run_video(cfg, video_path, source_type="video", camera_index=0,
              save_frames=False, sound=True):
    """
    对单个视频/摄像头跑完整推理，返回结果字典。
    云端通常传 source_type="video" + video_path。
    """
    device = cfg.resolved_device()
    detector = PoseDetector(cfg.abs_pose_model, device=device,
                            smooth_keypoints=cfg.kpt_smooth_enabled,
                            smooth_max_age=cfg.kpt_smooth_max_age,
                            min_conf=cfg.kpt_min_conf)
    classifier = FallClassifier(cfg, device=device)
    sm = StateMachine(cfg.fall_threshold, cfg.alert_hold_seconds,
                      cfg.recover_frames, cfg.max_missing_frames,
                      cfg.drop_gate_enabled, cfg.drop_speed_thresh, cfg.drop_window)
    alerter = Alerter(cfg.abs_log_file, sound=sound and cfg.sound,
                      notifier=get_notifier(cfg))

    src = camera_index if source_type == "camera" else video_path
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开输入源: {src}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    start = time.time()
    records = []
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            if source_type == "video":
                break
            continue
        # 计时基准：视频文件必须用"视频自己的时间轴"(帧号/fps)，
        # 否则 CPU 推理慢时墙钟时间远大于视频时间，状态机的"保持 N 秒"
        # 会完全脱离视频内容，导致视频模式判定异常。摄像头是实时的，墙钟即可。
        if source_type == "video":
            t = n / fps
        else:
            t = time.time() - start
        det = detector.detect(frame)
        kpts = det["keypoints"]
        missing = not det["found"]
        score = classifier.update(kpts, t, bbox=det.get("bbox"))
        cy = None if missing else body_centroid_y(kpts)
        state_name, do_alert = sm.update(score, t, missing=missing, drop_y=cy)
        if do_alert:
            # 日志里记"倒地开始~确认告警"的视频秒数，而不是绝对时间戳
            alerter.alert(source_type, max(0.0, t - cfg.alert_hold_seconds), t,
                          score, state_name)
        if save_frames:
            # 分项记录：诊断"识别不出"时，看 found/geo/lstm 就知道卡在哪一环
            records.append({
                "sec": round(t, 3),
                "score": round(score, 3),
                "state": state_name,
                "found": not missing,
                "n_kpts": int(np.count_nonzero(kpts[:, 2] > 0.2)),
                "geo": round(float(classifier.last_geo_score), 3),
                "lstm": round(float(classifier.last_lstm_score), 3),
            })
        n += 1
        if frame_count and n % 100 == 0:
            print(f"  已处理 {n}/{frame_count} 帧 ...")

    cap.release()
    duration = time.time() - start
    result = {
        "source": video_path if source_type == "video" else f"camera:{camera_index}",
        "fps": round(fps, 2),
        "frame_count": n,
        "duration_sec": round(duration, 2),           # 实际处理耗时(墙钟)
        "video_duration_sec": round(n / fps, 2),     # 视频内容时长(按帧率)
        "time_base": "video_frames" if source_type == "video" else "wall_clock",
        "using_lstm": classifier.using_lstm,
        "alerts": alerter.events,
        "summary": {
            "total_alerts": len(alerter.events),
            "processed_frames": n,
        },
    }
    if save_frames:
        result["frames"] = records
    return result


def main():
    ap = argparse.ArgumentParser(description="无头摔倒检测推理")
    ap.add_argument("--video", default=None, help="视频文件路径")
    ap.add_argument("--source", default=None, help="camera / video（覆盖配置）")
    ap.add_argument("--camera-index", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-json", default=None, help="结果 json 输出路径")
    ap.add_argument("--save-frames", action="store_true", help="是否记录每帧分数（论文实验用）")
    ap.add_argument("--no-sound", action="store_true", help="关闭提示音")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.source:
        cfg.source = args.source
    if args.camera_index is not None:
        cfg.camera_index = args.camera_index
    if args.video:
        cfg.video_path = args.video
        cfg.source = "video"

    if cfg.source == "video" and not cfg.video_path:
        print("错误：source=video 时必须用 --video 指定视频路径。")
        sys.exit(1)

    print(f"设备: {cfg.resolved_device()}  输入: {cfg.source}")
    print(f"LSTM 权重: {cfg.abs_lstm_weights}  (不存在则几何兜底)\n")

    try:
        result = run_video(
            cfg,
            video_path=cfg.video_path,
            source_type=cfg.source,
            camera_index=cfg.camera_index,
            save_frames=args.save_frames,
            sound=not args.no_sound,
        )
    except Exception as e:
        print(f"推理失败: {e}")
        sys.exit(1)

    out_json = args.out_json or os.path.join(cfg.abs_results_dir, "results.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)

    print(f"\n推理完成：处理 {result['frame_count']} 帧，告警 {result['summary']['total_alerts']} 次")
    print(f"结果已写入: {out_json}")
    print(f"告警日志: {cfg.abs_log_file}")


if __name__ == "__main__":
    main()
