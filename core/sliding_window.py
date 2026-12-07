# -*- coding: utf-8 -*-
"""
滑动窗口工具：把"逐帧关键点序列"切成等长的时序窗口，喂给 LSTM。

两种用法：
1) sliding_windows(seq, window, stride)：对一个已经抽好的长序列整体切窗（训练/离线用）。
2) frame_buffer_windows：实时推理时，维护一个帧缓冲，每来一帧判断是否该切一个新窗口。
"""
import numpy as np


def sliding_windows(seq: np.ndarray, window: int, stride: int):
    """
    把序列 seq 切成多个长度为 window 的窗口。
    seq 形状: (T, D) 或 (T, 17, 2)
    返回: np.ndarray，形状 (num_windows, window, D) 或 (num_windows, window, 17, 2)
          若序列太短不足一个窗口，则返回一个把序列后置补零到 window 的窗口。
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim == 2:
        T, D = seq.shape
        out = []
        if T < window:
            pad = np.zeros((window, D), dtype=np.float32)
            pad[:T] = seq
            return np.array([pad])
        start = 0
        while start + window <= T:
            out.append(seq[start:start + window])
            start += stride
        return np.array(out, dtype=np.float32)
    else:  # (T,17,2)
        T = seq.shape[0]
        D = seq.shape[1:]
        out = []
        if T < window:
            pad = np.zeros((window,) + D, dtype=np.float32)
            pad[:T] = seq
            return np.array([pad])
        start = 0
        while start + window <= T:
            out.append(seq[start:start + window])
            start += stride
        return np.array(out, dtype=np.float32)


class FrameBuffer:
    """实时帧缓冲：只保留最近 window+stride 帧，按步长产出新窗口。"""

    def __init__(self, window: int, stride: int, dim: int = 34):
        self.window = window
        self.stride = stride
        self.dim = dim
        self.frames = []          # 每帧是 (dim,) 的向量（17*2）
        self.since_last = 0       # 距上次产出窗口又来了几帧

    def push(self, vec: np.ndarray):
        """压入一帧特征向量(vec 形状 (dim,))，返回：若凑够一个新窗口则返回该窗口(ndarray,window,dim)，否则返回 None。"""
        self.frames.append(np.asarray(vec, dtype=np.float32).reshape(self.dim))
        maxlen = self.window + self.stride
        if len(self.frames) > maxlen:
            self.frames.pop(0)
        self.since_last += 1
        if len(self.frames) >= self.window and self.since_last >= self.stride:
            self.since_last = 0
            return np.array(self.frames[-self.window:], dtype=np.float32)
        return None

    def reset(self):
        self.frames.clear()
        self.since_last = 0
