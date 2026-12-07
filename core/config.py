# -*- coding: utf-8 -*-
"""
配置加载：读取 config.yaml，做路径解析与设备自动选择。
初学者无需关心本文件细节，只需知道：任何模块都通过 get_config() 拿到统一参数。
"""
import os
import yaml
from dataclasses import dataclass, field
from typing import Any


# 项目根目录：本文件在 fall_detection/core/config.py，根目录是上两级
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve(path: str) -> str:
    """把配置里的相对路径解析为绝对路径（相对项目根目录）。"""
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


@dataclass
class Config:
    """把 config.yaml 的内容映射成一个方便使用的对象。"""
    raw: dict = field(default_factory=dict)

    # 设备与模型
    device: str = "auto"
    pose_model: str = "yolov8n-pose.pt"
    lstm_weights: str = "model/weights/lstm_fall.pt"
    data_dir: str = "../datasets"
    results_dir: str = "results"

    # 滑窗
    window_size: int = 30
    stride: int = 15
    input_dim: int = 34

    # 状态机
    fall_threshold: float = 0.5
    alert_hold_seconds: float = 3.0
    recover_frames: int = 5
    max_missing_frames: int = 8

    # 骤降沿闸门（降误报）
    drop_gate_enabled: bool = False
    drop_speed_thresh: float = 0.35
    drop_window: float = 0.6

    # 几何兜底
    fallback_aspect_thresh: float = 1.0
    fallback_low_center: float = 0.6
    # 几何与 LSTM 融合：LSTM 在新相机/房间上常"认不出躺地"（分数停在~0.1），
    # 开启后用 max(LSTM, 几何) 兜住"明显横躺/贴地"的情况。默认开启。
    use_geometric: bool = True
    # 进阶几何（躯干倾角 / 头髋相对高度）
    geo_use_torso: bool = True
    geo_tilt_thresh: float = 0.45
    geo_head_hip_thresh: float = 0.18
    # 分数 EMA 平滑（0=关闭）
    score_smooth: float = 0.0
    # 抗遮挡 / 关键点缺失
    kpt_smooth_enabled: bool = True
    kpt_smooth_max_age: int = 5
    kpt_min_conf: float = 0.15
    geo_use_box_fallback: bool = True

    # 输入源
    source: str = "camera"
    camera_index: int = 0
    video_path: str = ""

    # 告警输出
    log_file: str = "results/alerts.log"
    sound: bool = True
    popup: bool = True

    # 远程告警推送（企业微信群机器人 → 家属手机），字段见 config.yaml 的 notify 段
    notify: dict = field(default_factory=dict)

    @property
    def abs_data_dir(self) -> str:
        return _resolve(self.data_dir)

    @property
    def abs_results_dir(self) -> str:
        return _resolve(self.results_dir)

    @property
    def abs_lstm_weights(self) -> str:
        return _resolve(self.lstm_weights)

    @property
    def abs_log_file(self) -> str:
        return _resolve(self.log_file)

    @property
    def abs_pose_model(self) -> str:
        """解析 YOLOv8 权重路径：
        1) 配置给的是绝对/相对路径且存在 → 直接用；
        2) 只给了文件名 → 先去 data_dir/_models 下找本地已下载权重，找不到再交给 ultralytics 自动下载。
        """
        p = self.pose_model
        if os.path.isabs(p) or os.path.exists(_resolve(p)):
            return _resolve(p) if not os.path.isabs(p) else p
        # 仅文件名：优先用本地已下权重
        cand = os.path.join(self.abs_data_dir, "_models", os.path.basename(p))
        if os.path.exists(cand):
            return cand
        # 否则返回原始名字，交给 ultralytics 自动下载
        return p

    def resolved_device(self) -> str:
        """自动选择设备：有 CUDA 用 cuda:0，否则 cpu。"""
        if self.device in ("cuda", "gpu"):
            return "cuda:0" if _cuda_available() else "cpu"
        if self.device == "cpu":
            return "cpu"
        # auto
        return "cuda:0" if _cuda_available() else "cpu"


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _inject_local_secrets() -> None:
    """把本机私密 Webhook 注入环境变量，绝不写进会提交的 config.yaml。

    secrets.local.yaml 已在 .gitignore 中忽略，格式见 secrets.local.example.yaml：
        wecom_webhooks:
          - "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxx"
    只注入环境变量 FALLDET_WECOM_WEBHOOK（由 core/notifier.py 读取并去重），
    不覆盖 config.yaml 的任何字段——网页端改参数写回 config.yaml 仍然生效。
    如果系统里已经设了同名环境变量，以系统设置为准。
    """
    path = os.path.join(PROJECT_ROOT, "secrets.local.yaml")
    if not os.path.exists(path) or os.environ.get("FALLDET_WECOM_WEBHOOK"):
        return
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        urls = [str(u).strip() for u in (data.get("wecom_webhooks") or []) if str(u).strip()]
        if urls:
            os.environ["FALLDET_WECOM_WEBHOOK"] = ",".join(urls)
            print("[配置] 已从 secrets.local.yaml 载入本机 Webhook（未写入 config.yaml）")
    except Exception as e:
        # 私密文件损坏不能拖垮整个服务：忽略它，退回无远程推送模式
        print(f"[配置] secrets.local.yaml 读取失败，已忽略: {type(e).__name__}: {e}")


def load_config(path: str = None) -> Config:
    """加载配置文件。path 不传时默认用项目根目录下的 config.yaml。"""
    _inject_local_secrets()
    if path is None:
        path = os.path.join(PROJECT_ROOT, "config.yaml")
    path = _resolve(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到配置文件: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    cfg = Config(raw=data)
    # 把 yaml 里的字段填进来（只填 Config 有的字段，其余忽略）
    for key, val in data.items():
        if hasattr(cfg, key):
            setattr(cfg, key, val)
    # 确保结果目录存在
    os.makedirs(cfg.abs_results_dir, exist_ok=True)
    return cfg
