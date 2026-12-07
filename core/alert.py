# -*- coding: utf-8 -*-
"""
告警层：把一次确认的摔倒事件落盘（日志）+ 播放提示音。

说明：
  - 日志写入 alerts.log：含时间、来源、起始/结束时刻、置信度。
  - 远程推送：配置了 notify（企业微信群机器人 Webhook）时，同步推送到家属手机。
  - 提示音跨平台：Windows 用 winsound；Linux/Mac 用系统播放器播放一段生成的蜂鸣；都没有则终端响铃。
  - 弹窗(QMessageBox)只在 GUI 里做（见 gui/app.py），无头 CLI 不弹窗。
"""
import os
import time
import wave
import struct
import math
import shutil
import subprocess
import tempfile

from .notifier import get_notifier

_DEVNULL = subprocess.DEVNULL


class Alerter:
    def __init__(self, log_file: str, sound: bool = True, notifier=None):
        """
        notifier: core.notifier.NotifierHub 实例（可选）。
                  传入后每次确认告警都会异步推送到家属手机（企业微信群机器人），
                  推送失败不影响本函数返回，也不会拖慢检测主流程。
        """
        self.log_file = log_file
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        self.sound = sound
        self.notifier = notifier
        self.events = []          # 记录所有告警事件，便于导出 results.json
        self._wav_cache = None

    def alert(self, source: str, start_t: float, end_t: float, score: float,
              state_name: str = "倒地静止"):
        """记录一次告警。start_t/end_t 为相对视频起始的秒数（实时摄像头则为系统时间戳）。"""
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = (f"{ts} | 来源={source} | 状态={state_name} | "
                f"起={start_t:.2f}s 止={end_t:.2f}s | 置信度={score:.3f}")
        with open(self.log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        ev = {
            "time": ts, "source": source, "state": state_name,
            "start_sec": round(start_t, 2), "end_sec": round(end_t, 2),
            "score": round(score, 3),
        }
        self.events.append(ev)
        print(f"[告警] {line}")
        if self.notifier is not None:
            try:
                pushed = self.notifier.notify_fall(ev)
                if pushed.get("suppressed"):
                    print("[推送] 已触发防轰炸去抖，本次未推送")
                elif pushed.get("sent"):
                    print(f"[推送] 已推送到: {', '.join(pushed['sent'])}")
            except Exception as e:
                print(f"[推送] 推送环节出错（不影响告警）: {e}")
        if self.sound:
            self.play_sound()
        return ev

    def play_sound(self):
        """跨平台提示音。"""
        # 1) Windows 原生蜂鸣
        try:
            import winsound
            winsound.Beep(1000, 600)
            return
        except ImportError:
            pass
        except Exception:
            pass
        # 2) 其他系统：生成 wav 并交给系统播放器
        wav = self._get_beep_wav()
        for exe in ("aplay", "paplay", "afplay", "play"):
            if shutil.which(exe):
                try:
                    subprocess.run([exe, wav], stdout=_DEVNULL, stderr=_DEVNULL, timeout=3)
                    return
                except Exception:
                    continue
        # 3) 兜底：终端响铃
        print("\a", end="", flush=True)

    def _get_beep_wav(self):
        if self._wav_cache and os.path.exists(self._wav_cache):
            return self._wav_cache
        path = os.path.join(tempfile.gettempdir(), "fall_alert_beep.wav")
        try:
            sr = 44100
            dur = 0.6
            freq = 1000.0
            n = int(sr * dur)
            with wave.open(path, "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                frames = []
                for i in range(n):
                    v = int(32767 * 0.6 * math.sin(2 * math.pi * freq * i / sr))
                    frames.append(struct.pack("<h", v))
                wf.writeframes(b"".join(frames))
            self._wav_cache = path
        except Exception:
            pass
        return path
