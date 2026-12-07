# -*- coding: utf-8 -*-
"""
会话推理运行时：给每个浏览器会话维护一套独立的
"姿态检测器 + 分类器 + 状态机"，保证多人同时打开页面互不串扰。

不依赖 PyQt5 / 摄像头设备，纯 OpenCV 计算，云端 headless 可直接运行。
"""
import os
import sys
import time
import base64
import threading
import traceback

import numpy as np
import cv2

# 允许 `python webapp/app.py` 直接运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import load_config
from core.pose_detector import PoseDetector, body_centroid_y
from core.fall_classifier import FallClassifier
from core.state_machine import StateMachine
from core.notifier import get_notifier

SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
            (8, 10), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (5, 6)]

STATE_COLORS = {
    "站立": (60, 180, 75),
    "摔倒过程": (0, 165, 255),
    "倒地静止": (40, 40, 235),
}

# OpenCV 的 Hershey 字体不支持中文，云端 Linux 也未必装了中文字体。
# 叠加层统一用 ASCII 标签，中文状态由网页前端渲染。
STATE_LABELS = {
    "站立": "STANDING",
    "摔倒过程": "FALLING",
    "倒地静止": "LYING",
}

MAX_SESSIONS = 24          # 云端内存保护：每个会话各自持有一套 YOLO + LSTM


def _build_detector(cfg):
    return PoseDetector(cfg.abs_pose_model, device=cfg.resolved_device(),
                        smooth_keypoints=cfg.kpt_smooth_enabled,
                        smooth_max_age=cfg.kpt_smooth_max_age,
                        min_conf=cfg.kpt_min_conf)


def _build_sm(cfg):
    return StateMachine(cfg.fall_threshold, cfg.alert_hold_seconds,
                        cfg.recover_frames, cfg.max_missing_frames,
                        cfg.drop_gate_enabled, cfg.drop_speed_thresh,
                        cfg.drop_window)


def draw_overlay(bgr, kpts, bbox, state_name, score, found, min_conf=0.15):
    """在画面上叠加骨架 / 检测框 / 状态文字，返回 BGR 帧。"""
    h, w = bgr.shape[:2]
    color = STATE_COLORS.get(state_name, (240, 240, 240))
    if found and kpts is not None:
        # 检测框（关键点缺失时特别有用，能看出"人还在但骨架没抓全"）
        if bbox is not None and len(bbox) == 4:
            x0, y0, x1, y1 = bbox
            cv2.rectangle(bgr, (int(x0 * w), int(y0 * h)),
                          (int(x1 * w), int(y1 * h)), (255, 200, 60), 2)
        pts = [(int(kpts[j, 0] * w), int(kpts[j, 1] * h), kpts[j, 2])
               for j in range(17)]
        for a, b in SKELETON:
            pa, pb = pts[a], pts[b]
            if pa[2] > min_conf and pb[2] > min_conf:
                cv2.line(bgr, (pa[0], pa[1]), (pb[0], pb[1]), color, 2)
        for p in pts:
            if p[2] > min_conf:
                cv2.circle(bgr, (p[0], p[1]), 4, (30, 30, 235), -1)
    n_vis = 0 if kpts is None else int(np.count_nonzero(kpts[:, 2] > min_conf))
    label = STATE_LABELS.get(state_name, "UNKNOWN")
    cv2.rectangle(bgr, (0, 0), (w, 40), (22, 26, 34), -1)
    cv2.putText(bgr, f"{label}   score {score:.2f}   kpts {n_vis}/17",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
    return bgr


class InferenceSession:
    """一个浏览器会话对应一个实例。"""

    def __init__(self, sid: str, cfg):
        self.sid = sid
        self.cfg = cfg
        self.lock = threading.Lock()
        self.last_active = time.time()
        self.t0 = time.time()
        self.alerts = []
        self.reset()

    def reset(self):
        """开始一次新检测时调用：清空状态机/滑窗/告警记录。"""
        self.detector = _build_detector(self.cfg)
        self.classifier = FallClassifier(self.cfg, device=self.cfg.resolved_device())
        self.sm = _build_sm(self.cfg)
        self.t0 = time.time()
        self.alerts = []
        self.last_active = time.time()

    def reload_config(self, cfg):
        """参数被网页改过 / 训练出新权重后，重建内部组件。"""
        self.cfg = cfg
        self.reset()

    def process_jpeg(self, jpeg_bytes: bytes, t=None) -> dict:
        with self.lock:
            self.last_active = time.time()
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("无法解码上传的图像帧")
            if t is None:
                t = time.time() - self.t0

            det = self.detector.detect(bgr)
            kpts = det["keypoints"]
            bbox = det.get("bbox")
            found = bool(det["found"])

            score = self.classifier.update(kpts, t, bbox=bbox)
            cy = body_centroid_y(kpts) if found else None
            state_name, do_alert = self.sm.update(score, t, missing=not found, drop_y=cy)

            overlay = draw_overlay(bgr.copy(), kpts, bbox, state_name, score,
                                   found, self.cfg.kpt_min_conf)
            ok, buf = cv2.imencode(".jpg", overlay,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            img_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

            ev = None
            if do_alert:
                ev = {
                    "time": time.strftime("%H:%M:%S"),
                    "start_sec": round(max(0.0, t - self.cfg.alert_hold_seconds), 2),
                    "end_sec": round(t, 2),
                    "score": round(score, 3),
                    "state": state_name,
                }
                self.alerts.append(ev)
                # 写本地告警日志（云端也留痕），但不播放声音
                try:
                    os.makedirs(os.path.dirname(self.cfg.abs_log_file), exist_ok=True)
                    with open(self.cfg.abs_log_file, "a", encoding="utf-8") as fh:
                        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | 来源=web | "
                                 f"状态={state_name} | 起={ev['start_sec']}s "
                                 f"止={ev['end_sec']}s | 置信度={score:.3f}\n")
                except Exception:
                    pass
                # 推送到家属手机（企业微信群机器人）；异步线程、失败不影响推理
                try:
                    ev2 = dict(ev, source="web")
                    pushed = get_notifier(self.cfg).notify_fall(ev2)
                    if pushed.get("sent"):
                        print(f"[推送] 已推送到: {', '.join(pushed['sent'])}")
                except Exception:
                    traceback.print_exc()

            n_vis = int(np.count_nonzero(kpts[:, 2] > self.cfg.kpt_min_conf))
            return {
                "image": img_b64,
                "score": round(float(score), 3),
                "state": state_name,
                "found": found,
                "n_kpts": n_vis,
                "geo": round(float(self.classifier.last_geo_score), 3),
                "lstm": round(float(self.classifier.last_lstm_score), 3),
                "alert": ev,
                "t": round(t, 3),
            }


class SessionManager:
    """会话注册表 + 超时清理，避免云端长时间运行内存泄漏。"""

    def __init__(self, cfg, ttl_seconds: int = 1800):
        self.cfg = cfg
        self.ttl = ttl_seconds
        self.sessions = {}
        self.lock = threading.Lock()

    def _sweep(self):
        now = time.time()
        dead = [k for k, v in self.sessions.items()
                if now - v.last_active > self.ttl]
        for k in dead:
            self.sessions.pop(k, None)

    def get(self, sid: str, fresh: bool = False) -> InferenceSession:
        if not sid:
            raise ValueError("缺少会话 id")
        with self.lock:
            self._sweep()
            s = self.sessions.get(sid)
            if s is None:
                # 超过上限时先挤掉最久没活动的会话，避免云端内存被撑爆
                if len(self.sessions) >= MAX_SESSIONS:
                    oldest = min(self.sessions.items(), key=lambda kv: kv[1].last_active)[0]
                    self.sessions.pop(oldest, None)
                s = InferenceSession(sid, self.cfg)
                self.sessions[sid] = s
            elif fresh:
                s.reset()
            return s

    def drop(self, sid: str):
        with self.lock:
            self.sessions.pop(sid, None)

    def reload_all(self, cfg):
        """配置/权重更新后，让所有会话用新参数重建。"""
        self.cfg = cfg
        with self.lock:
            for s in self.sessions.values():
                try:
                    s.reload_config(cfg)
                except Exception:
                    traceback.print_exc()
