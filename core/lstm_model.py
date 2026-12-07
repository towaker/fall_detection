# -*- coding: utf-8 -*-
"""
时序层：LSTM 二分类网络（摔倒 / 日常活动 ADL）。
输入：一个时序窗口的关键点特征，形状 (seq_len, 34)，其中 34 = 17 关键点 × (x, y)。
输出：该窗口是"摔倒"的概率，标量 ∈ [0, 1]。

网络结构（简单、好训、够用）：
    输入(34) -> LSTM(隐藏64, 2层) -> 取最后时刻隐状态 -> 全连接(64->1) -> Sigmoid
"""
import os
import numpy as np

try:
    import torch
    import torch.nn as nn
    _TORCH = True
except Exception:
    _TORCH = False


class FallLSTM(nn.Module):
    def __init__(self, input_dim: int = 34, hidden_dim: int = 64,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch, seq, input_dim)
        out, (h_n, c_n) = self.lstm(x)
        last = out[:, -1, :]              # 取最后时刻的输出
        logits = self.fc(last)
        return self.sigmoid(logits).squeeze(-1)   # (batch,)


def build_model(input_dim: int = 34) -> "FallLSTM":
    if not _TORCH:
        raise ImportError("未安装 torch，无法构建 LSTM。请先: pip install torch")
    return FallLSTM(input_dim=input_dim)


def load_lstm(weights_path: str, input_dim: int = 34, device: str = "cpu"):
    """
    加载训练好的 LSTM 权重。
    返回 (model, device)；若权重文件不存在，返回 (None, device) 由上层改用几何兜底。
    兼容两种保存格式：
      - 旧版：直接是 state_dict
      - 新版：{'state_dict', 'hidden_dim', 'num_layers', 'input_dim'}（带超参，自动重建网络）
    """
    if not _TORCH:
        raise ImportError("未安装 torch，无法加载 LSTM。请先: pip install torch")
    if not os.path.exists(weights_path):
        return None, device
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    try:
        state = torch.load(weights_path, map_location=dev, weights_only=False)
        # 新版带超参
        if isinstance(state, dict) and "state_dict" in state:
            hid = int(state.get("hidden_dim", 64))
            nly = int(state.get("num_layers", 2))
            ind = int(state.get("input_dim", input_dim))
            model = FallLSTM(input_dim=ind, hidden_dim=hid, num_layers=nly)
            model.load_state_dict(state["state_dict"])
        else:
            model = FallLSTM(input_dim=input_dim)
            model.load_state_dict(state)
        model.to(dev)
        model.eval()
    except Exception as e:
        # 权重文件被写坏（例如训练任务在替换权重时进程被强杀）时，
        # 绝不能让整个推理服务起不来：退回几何兜底，并在控制台明确提示可回退的文件。
        print(f"[FallLSTM] 权重加载失败，已退回几何兜底模式: {type(e).__name__}: {e}")
        print(f"[FallLSTM] 请检查 {weights_path}，或从 model/weights/*.bak.*.pt 手动恢复。")
        return None, device
    return model, dev


class LstmClassifierBackend:
    """对单窗口做推理的小封装，避免重复写 device/unsqueeze。"""

    def __init__(self, model, device):
        self.model = model
        self.device = device

    def predict(self, window: np.ndarray) -> float:
        """
        window: (window_size, 34) 的 numpy 数组。
        返回摔倒概率 float。
        """
        x = torch.from_numpy(np.asarray(window, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p = self.model(x)
        return float(p.item())
