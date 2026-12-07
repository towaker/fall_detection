# -*- coding: utf-8 -*-
"""
本地 GUI（PyQt5）：实时摄像头 / 视频文件 双模式摔倒检测演示。

界面元素：
  - 主画面：原始画面 + 人体骨架叠加 + 当前状态文字 + 摔倒概率
  - 状态标签：站立 / 摔倒过程 / 倒地静止
  - 告警提示条：确认摔倒时变红
  - 按钮：开始 / 停止 / 切换输入（摄像头 ↔ 视频文件）

架构：推理放在 QThread 里跑，避免卡界面；OpenCV 负责采集与渲染。
仅本地使用；云端无显示器请用 infer_cli.py（不依赖 PyQt5）。

运行：
    python gui/app.py                # 用 config.yaml 里的 source
    python gui/app.py --source video --video 某视频.mp4
"""
import os
import sys
import time
import argparse

# 让脚本能被 `python gui/app.py` 直接运行：把项目根加入搜索路径。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QWidget, QFileDialog, QMessageBox,
)

from core.config import load_config
from core.pose_detector import PoseDetector, COCO_KPTS, body_centroid_y
from core.fall_classifier import FallClassifier
from core.state_machine import StateMachine
from core.alert import Alerter
from core.notifier import get_notifier

# 骨架连线（索引对）
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
            (8, 10), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (5, 6)]

STATE_COLORS = {
    "站立": (0, 200, 0),
    "摔倒过程": (0, 165, 255),
    "倒地静止": (0, 0, 255),
}


def draw_skeleton(frame, kpts, state_name="站立", score=0.0):
    """在画面上叠加骨架、状态文字、概率。返回带叠加的 BGR 帧。"""
    h, w = frame.shape[:2]
    pts = [(int(kpts[j, 0] * w), int(kpts[j, 1] * h), kpts[j, 2]) for j in range(17)]
    color = STATE_COLORS.get(state_name, (255, 255, 255))
    for a, b in SKELETON:
        pa, pb = pts[a], pts[b]
        if pa[2] > 0.3 and pb[2] > 0.3:
            cv2.line(frame, (pa[0], pa[1]), (pb[0], pb[1]), color, 3)
    for p in pts:
        if p[2] > 0.3:
            cv2.circle(frame, (p[0], p[1]), 4, (0, 0, 255), -1)
    # 状态文字
    txt = f"状态: {state_name}  概率: {score:.2f}"
    cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 0), -1)
    cv2.putText(frame, txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return frame


class InferenceThread(QThread):
    frame_signal = pyqtSignal(np.ndarray)
    state_signal = pyqtSignal(str, float)
    alert_signal = pyqtSignal(dict)

    def __init__(self, cfg, source_type, video_path="", camera_index=0):
        super().__init__()
        self.cfg = cfg
        self.source_type = source_type      # "camera" / "video"
        self.video_path = video_path
        self.camera_index = camera_index
        self._running = False
        self._detector = None
        self._classifier = None
        self._sm = None
        self._alerter = None
        self._records = []                  # 每帧记录，便于导出 CSV

    def run(self):
        self._running = True
        try:
            device = self.cfg.resolved_device()
            self._detector = PoseDetector(self.cfg.abs_pose_model, device=device,
                                          smooth_keypoints=self.cfg.kpt_smooth_enabled,
                                          smooth_max_age=self.cfg.kpt_smooth_max_age,
                                          min_conf=self.cfg.kpt_min_conf)
            self._classifier = FallClassifier(self.cfg, device=device)
            self._sm = StateMachine(self.cfg.fall_threshold, self.cfg.alert_hold_seconds,
                                    self.cfg.recover_frames, self.cfg.max_missing_frames,
                                    self.cfg.drop_gate_enabled, self.cfg.drop_speed_thresh,
                                    self.cfg.drop_window)
            self._alerter = Alerter(self.cfg.abs_log_file, sound=self.cfg.sound,
                                    notifier=get_notifier(self.cfg))

            src = self.camera_index if self.source_type == "camera" else self.video_path
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                self.alert_signal.emit({"error": f"无法打开输入源: {src}"})
                return

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            start = time.time()
            frame_idx = 0
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    if self.source_type == "video":
                        self.alert_signal.emit({"info": "视频播放完毕"})
                        break
                    continue
                # 计时基准：视频文件按"帧号/fps"走视频时间轴；摄像头是实时的用墙钟。
                # 不能一律用墙钟，否则 CPU 慢时"保持 N 秒"会脱离视频内容。
                if self.source_type == "video":
                    t = frame_idx / fps
                else:
                    t = time.time() - start
                det = self._detector.detect(frame)
                kpts = det["keypoints"]
                missing = not det["found"]
                score = self._classifier.update(kpts, t, bbox=det.get("bbox"))
                cy = None if missing else body_centroid_y(kpts)
                state_name, do_alert = self._sm.update(score, t, missing=missing, drop_y=cy)

                self._records.append((round(t, 3), round(score, 3), state_name))
                draw_skeleton(frame, kpts, state_name, score)
                if do_alert:
                    ev = self._alerter.alert(
                        self.source_type, max(0.0, t - self.cfg.alert_hold_seconds),
                        t, score, state_name)
                    self.alert_signal.emit(ev)
                self.frame_signal.emit(frame.copy())
                self.state_signal.emit(state_name, score)
                # 仅视频模式按帧率限速播放；摄像头模式不 sleep（避免掉帧、延迟累积）
                if self.source_type == "video":
                    time.sleep(1.0 / max(1.0, fps) * 0.5)
                frame_idx += 1
            cap.release()
            self._save_records()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.alert_signal.emit({"error": f"推理线程异常: {type(e).__name__}: {e}"})

    def _save_records(self):
        if not self._records:
            return
        import csv
        os.makedirs(self.cfg.abs_results_dir, exist_ok=True)
        out = os.path.join(self.cfg.abs_results_dir,
                          f"session_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["sec", "score", "state"])
            w.writerows(self._records)
        print(f"[GUI] 本段每帧记录已保存: {out}")

    def stop(self):
        self._running = False


class MainWindow(QMainWindow):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("独居老人摔倒检测与告警系统")
        self.resize(960, 720)

        self.video_label = QLabel("点击「开始」启动检测")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background:black; color:white; font-size:18px;")
        self.video_label.setMinimumHeight(540)

        self.state_label = QLabel("状态: 未启动")
        self.state_label.setFont(QFont("Microsoft YaHei", 14))
        self.alert_bar = QLabel("")
        self.alert_bar.setStyleSheet("background:#2e7d32; color:white; font-size:16px; padding:6px;")
        self.alert_bar.setText("系统就绪")

        self.btn_start = QPushButton("开始")
        self.btn_stop = QPushButton("停止")
        self.btn_switch = QPushButton("切换输入(摄像头/视频)")
        self.btn_start.clicked.connect(self.on_start)
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_switch.clicked.connect(self.on_switch)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        btn_row.addWidget(self.btn_switch)

        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addWidget(self.state_label)
        layout.addWidget(self.alert_bar)
        layout.addLayout(btn_row)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        self.thread = None
        self.source_type = cfg.source
        self.video_path = cfg.video_path

    def _start_thread(self):
        if self.thread and self.thread.isRunning():
            return
        self.thread = InferenceThread(self.cfg, self.source_type,
                                     self.video_path, self.cfg.camera_index)
        self.thread.frame_signal.connect(self.on_frame)
        self.thread.state_signal.connect(self.on_state)
        self.thread.alert_signal.connect(self.on_alert)
        self.thread.start()

    def on_start(self):
        self._start_thread()

    def on_stop(self):
        if self.thread:
            self.thread.stop()
            self.thread.wait(2000)
        self.alert_bar.setStyleSheet("background:#2e7d32; color:white;")
        self.alert_bar.setText("已停止")

    def on_switch(self):
        if self.thread and self.thread.isRunning():
            self.thread.stop()
            self.thread.wait(2000)
        if self.source_type == "camera":
            path, _ = QFileDialog.getOpenFileName(
                self, "选择视频文件", "", "视频 (*.mp4 *.avi *.mov *.mkv)")
            if path:
                self.source_type = "video"
                self.video_path = path
                self.alert_bar.setText(f"已切到视频: {os.path.basename(path)}")
        else:
            self.source_type = "camera"
            self.alert_bar.setText("已切到摄像头")
        self._start_thread()

    def on_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        buf = bytes(rgb.data)
        img = QImage(buf, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888)
        pix = QPixmap.fromImage(img)
        self.video_label.setPixmap(pix.scaled(
            self.video_label.width(), self.video_label.height(), Qt.KeepAspectRatio))

    def on_state(self, state_name, score):
        self.state_label.setText(f"状态: {state_name}   摔倒概率: {score:.2f}")
        if state_name == "倒地静止":
            self.alert_bar.setStyleSheet("background:#c62828; color:white; font-size:16px; padding:6px;")
            self.alert_bar.setText("⚠ 检测到倒地静止，请确认是否摔倒！")
        elif state_name == "摔倒过程":
            self.alert_bar.setStyleSheet("background:#ef6c00; color:white; font-size:16px; padding:6px;")
            self.alert_bar.setText("疑似摔倒过程中…")
        else:
            self.alert_bar.setStyleSheet("background:#2e7d32; color:white; font-size:16px; padding:6px;")
            self.alert_bar.setText("正常")

    def on_alert(self, ev):
        if "error" in ev:
            QMessageBox.critical(self, "错误", ev["error"])
            return
        if "info" in ev:
            self.alert_bar.setStyleSheet("background:#1565c0; color:white; font-size:16px; padding:6px;")
            self.alert_bar.setText(ev["info"])
            return
        QMessageBox.warning(self, "摔倒告警",
                           f"检测到摔倒！\n时间: {ev.get('time')}\n"
                           f"来源: {ev.get('source')}\n"
                           f"起止: {ev.get('start_sec')}s ~ {ev.get('end_sec')}s\n"
                           f"置信度: {ev.get('score')}")
        self.alert_bar.setStyleSheet("background:#c62828; color:white; font-size:16px; padding:6px;")
        self.alert_bar.setText("⚠ 已确认摔倒，已记录并告警！")

    def closeEvent(self, event):
        if self.thread:
            self.thread.stop()
            self.thread.wait(2000)
        event.accept()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default=None, help="camera / video，覆盖配置")
    ap.add_argument("--video", default=None, help="视频文件路径（source=video 时）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.source:
        cfg.source = args.source
    if args.video:
        cfg.video_path = args.video
        cfg.source = "video"

    app = QApplication(sys.argv)
    win = MainWindow(cfg)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
