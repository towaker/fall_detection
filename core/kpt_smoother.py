# -*- coding: utf-8 -*-
"""
关键点时序补全器（解决"背对镜头 / 身体出画 / 遮挡"导致关键点忽隐忽现）。

思路：
    YOLOv8-pose 在非常规姿态（背对镜头向前卧倒）、人体部分出画、被家具遮挡时，
    单帧常常只给出很少几个低置信度关键点。但摔倒是一个连续过程，前一两帧的
    肩膀/髋部位置仍然有效，可以用历史帧把当前帧"丢掉"的点临时补回来。

关键约束（防止"人已经走了却还以为人在"）：
    - 只在最近 max_age 帧内补；
    - 补回来的置信度逐帧衰减 decay，**越补越不可信**，超过有效期自动失效；
    - 当前帧本身置信度足够高的点，永远以当前帧为准，不被历史覆盖。

默认只在【推理】时启用；离线抽取训练数据时不用，保证训练样本是真实检测结果。
"""
from collections import deque

import numpy as np

NUM_KPTS = 17


class KeypointSmoother:
    def __init__(self, max_age: int = 5, min_conf: float = 0.15, decay: float = 0.82):
        self.max_age = max(1, int(max_age))
        self.min_conf = float(min_conf)
        self.decay = float(decay)
        self.history = deque(maxlen=self.max_age)   # 每项是 (17,3) 的 ndarray

    def reset(self):
        self.history.clear()

    def apply(self, kpts: np.ndarray) -> np.ndarray:
        """输入 (17,3) 的 (x,y,conf)，返回补全后的副本。"""
        kpts = np.asarray(kpts, dtype=np.float32)
        if kpts.shape != (NUM_KPTS, 3):
            return kpts
        out = kpts.copy()

        # 历史从"最新"往"最旧"找；age=1 表示上一帧
        for age, prev in enumerate(reversed(self.history), start=1):
            if age > self.max_age:
                break
            weak = out[:, 2] < self.min_conf
            if not weak.any():
                break                       # 所有点都够可信，无需再往前找
            usable = (prev[:, 2] >= self.min_conf) & weak
            if usable.any():
                out[usable, 0] = prev[usable, 0]
                out[usable, 1] = prev[usable, 1]
                # 置信度按"借了几帧前的数据"衰减，保证不会无限续命
                out[usable, 2] = prev[usable, 2] * (self.decay ** age)

        # 关键：history 只能存【当前帧的真实观测】，不能存补全后的 out。
        # 否则补出来的高置信度点会被下一帧再次借走，形成自反馈，
        # 人已经离开画面却一直"看得见人"，造成严重误报。
        self.history.append(kpts.copy())
        return out
