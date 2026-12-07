# -*- coding: utf-8 -*-
"""
core 包：纯 Python 实现的核心算法，不依赖 PyQt5 / 任何 GUI。
可在 Windows 笔记本、也可在 Linux 无显示器（云端 headless）环境直接 import 运行。

包含：
    config      配置加载与路径解析
    pose_detector   YOLOv8-pose 关键点提取
    sliding_window  序列滑窗工具
    lstm_model      LSTM 网络定义与推理
    fall_classifier LSTM + 几何兜底 的统一时序分类接口
    state_machine   多帧误报抑制状态机
    alert           告警（日志 / 声音 / 弹窗）
"""
from .config import Config, load_config
from .pose_detector import PoseDetector
from .sliding_window import sliding_windows, FrameBuffer
from .lstm_model import FallLSTM, load_lstm
from .fall_classifier import FallClassifier
from .state_machine import StateMachine
from .alert import Alerter

__all__ = [
    "Config", "load_config",
    "PoseDetector",
    "sliding_windows", "FrameBuffer",
    "FallLSTM", "load_lstm",
    "FallClassifier",
    "StateMachine",
    "Alerter",
]
