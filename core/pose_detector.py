# -*- coding: utf-8 -*-
"""
感知层：用 YOLOv8-pose 逐帧检测人体，输出 COCO 17 个骨骼关键点。

关键点顺序（COCO，与 YOLOv8-pose 一致）：
    0 nose 1 left_eye 2 right_eye 3 left_ear 4 right_ear
    5 left_shoulder 6 right_shoulder 7 left_elbow 8 right_elbow
    9 left_wrist 10 right_wrist 11 left_hip 12 right_hip
    13 left_knee 14 right_knee 15 left_ankle 16 right_ankle

对外接口：PoseDetector.detect(frame) -> dict
    {
      "found": bool,                 # 是否检测到人
      "keypoints": np.ndarray,       # 形状 (17, 3)，每行 (x, y, conf)，坐标为"归一化到 [0,1]"
      "bbox": (x0,y0,x1,y1) 或 None, # 人体包围盒（归一化坐标）
    }
归一化：x/W, y/H，方便后续 LSTM 对分辨率不敏感。
"""
import os
import numpy as np

from .kpt_smoother import KeypointSmoother

COCO_KPTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
NUM_KPTS = 17


class PoseDetector:
    def __init__(self, weights: str, device: str = "auto",
                 smooth_keypoints: bool = False, smooth_max_age: int = 5,
                 min_conf: float = 0.15):
        """
        weights          : 权重路径或文件名（见 Config.abs_pose_model 的解析逻辑）
        device           : "auto" / "cuda" / "cpu"
        smooth_keypoints : 是否启用"关键点时序补全"。推理时建议开；
                           离线抽取训练数据(data/extract_keypoints.py)不要开，
                           保证训练样本是真实检测结果。
        smooth_max_age   : 最多借用最近几帧的关键点（越大越能抗遮挡，但越容易残留）
        min_conf         : 低于此置信度视为"该点当前帧不可见"，才去历史里借
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("未安装 ultralytics，请先: pip install ultralytics")

        self.device = device
        self.min_conf = float(min_conf)
        self.model = YOLO(weights)
        self.model.to(device if device != "auto" else ("cuda:0" if _cuda_ok() else "cpu"))
        # 记录图像尺寸，用于归一化
        self._last_wh = (1, 1)
        self.smoother = (KeypointSmoother(max_age=smooth_max_age, min_conf=min_conf)
                         if smooth_keypoints else None)

    def _finish(self, kpts: np.ndarray, bbox):
        """统一收尾：推理期做关键点时序补全，再由"借回来的点 + 检测框"决定是否算检测到人。

        这是抗遮挡的关键：YOLOv8-pose 在背对镜头卧倒 / 身体出画时，会返回
        xy.shape=(1,0,2)、conf=None、boxes=0 的退化结果。以前这一帧直接判
        "没检测到人"，滑窗里被塞进全 0，状态机也被计入 missing；
        现在先用最近几帧把关键点借回来，让人体轨迹不中断。
        """
        if self.smoother is not None:
            kpts = self.smoother.apply(kpts)
        n_vis = int(np.count_nonzero(kpts[:, 2] > self.min_conf))

        if bbox is None and n_vis >= 3:
            vis = kpts[:, 2] > self.min_conf
            xs, ys = kpts[vis, 0], kpts[vis, 1]
            bbox = (float(xs.min()), float(ys.min()),
                    float(xs.max()), float(ys.max()))
        # 只要"借回来的关键点够用"或"检测框还在"，就认为画面里仍有人，
        # 避免单帧漏检把摔倒过程切成两段。补全点数会逐帧衰减，
        # 连续漏检超过 max_age 帧后自动变回 found=False，人离开画面不会残留。
        found = (n_vis >= 3) or (bbox is not None)
        return {"found": found, "keypoints": kpts, "bbox": bbox}

    def detect(self, frame: np.ndarray) -> dict:
        """对单帧 BGR 图像做推理，返回归一化关键点。"""
        h, w = frame.shape[:2]
        self._last_wh = (w, h)
        res = self.model(frame, verbose=False, device=self.device if self.device != "auto" else None)[0]

        kpts = np.zeros((NUM_KPTS, 3), dtype=np.float32)
        bbox = None

        xy = None
        c = None
        if res.keypoints is not None and len(res.keypoints) > 0:
            xy = res.keypoints.xy.cpu().numpy()      # 正常 (N,17,2)，退化时可能是 (N,0,2)
            conf = res.keypoints.conf
            c = conf.cpu().numpy() if conf is not None else None

        # 选置信度最高的人（有检测框按框置信度排，否则按可见点数量排）
        chosen = None
        if xy is not None and len(xy) > 0:
            try:
                if res.boxes is not None and len(res.boxes.conf) > 0:
                    order = np.argsort(-res.boxes.conf.cpu().numpy())
                else:
                    vis_cnt = [(xy[i][:, 0] > 0).sum() for i in range(len(xy))]
                    order = np.argsort(-np.array(vis_cnt))
            except Exception:
                order = list(range(len(xy)))
            # 防御：ultralytics 偶尔返回"关键点为空"的退化实例，其 xy 不是 (17,2)。
            # 必须挑一个关键点完整的人，否则当"本帧关键点全丢"处理，交给时序补全兜底。
            for idx in order:
                idx = int(idx)
                if idx < len(xy) and xy[idx].shape == (NUM_KPTS, 2):
                    chosen = idx
                    break

        if chosen is not None:
            i = chosen
            person = xy[i]                            # (17,2) 像素
            pc = c[i] if (c is not None and i < len(c) and c[i].shape == (NUM_KPTS,)) \
                else np.ones(NUM_KPTS)
            kpts[:, 0] = person[:, 0] / w
            kpts[:, 1] = person[:, 1] / h
            kpts[:, 2] = np.asarray(pc, dtype=np.float32)
            # 包围盒优先用 YOLO 的【检测框】：关键点大量缺失/被遮挡时，
            # 检测框通常仍在，比"关键点外接矩形"稳定得多。
            bbox = _yolo_box(res, i, w, h)
        else:
            # 关键点整体缺失：只要检测框还在，也把它交出去让几何判据兜底
            bbox = _best_box(res, w, h)

        return self._finish(kpts, bbox)


def _yolo_box(res, idx: int, w: int, h: int):
    """从 ultralytics 结果里取第 idx 个人的检测框，归一化到 [0,1]。失败返回 None。"""
    try:
        if res.boxes is None or len(res.boxes) <= idx:
            return None
        bx = res.boxes.xyxy.cpu().numpy()[idx]
        return (float(bx[0] / w), float(bx[1] / h),
                float(bx[2] / w), float(bx[3] / h))
    except Exception:
        return None


def _best_box(res, w: int, h: int):
    """关键点全丢时，取置信度最高的检测框（没有框返回 None）。"""
    try:
        if res.boxes is None or len(res.boxes) == 0:
            return None
        conf = res.boxes.conf.cpu().numpy()
        idx = int(np.argmax(conf)) if len(conf) else 0
        return _yolo_box(res, idx, w, h)
    except Exception:
        return None


def body_centroid_y(kpts) -> float:
    """从关键点算人体质心的归一化高度 y（0=画面顶，1=底）。

    优先用左右髋(11,12)的 y；髋不可见时退回所有可见关键点的平均 y。
    用于状态机的"骤降沿"检测：摔倒时质心会快速向下移动。
    检测不到足够关键点时返回 None。
    """
    kpts = np.asarray(kpts, dtype=np.float32)
    vis = kpts[:, 2] > 0.2
    if vis.sum() < 3:
        return None
    hips = kpts[[11, 12]]
    hv = hips[:, 2] > 0.2
    if hv.any():
        return float(hips[hv, 1].mean())
    return float(kpts[vis, 1].mean())


def _cuda_ok() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False
