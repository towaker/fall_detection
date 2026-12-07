# -*- coding: utf-8 -*-
"""
时序分类统一接口：把"每帧关键点"转成"每帧摔倒概率(0~1)"。

两种后端（按配置自动选择）：
  A) LSTM 后端：用训练好的 FallLSTM 对滑窗做二分类（正式方案）。
  B) 几何兜底后端：没训练权重时，用人体包围盒宽高比 + 身体中心高度
     粗略判断"躺平"，让系统在训练前也能立刻跑通演示。

对外接口：FallClassifier.update(keypoints, t) -> float(当前帧的摔倒概率)
    keypoints: (17, 3) 归一化关键点（x, y, conf）
"""
import numpy as np
from .sliding_window import FrameBuffer
from .lstm_model import load_lstm, LstmClassifierBackend


class GeometricFallback:
    """无需训练的几何启发式：判断"身体是否横躺/贴地"。

    两套判据取最大值：
      1) 包围盒：宽高比大 + 身体中心低（老办法，简单但受手臂/腿张开干扰）。
      2) 躯干几何（推荐）：用"肩中点 -> 髋中点"这条躯干线的倾斜度，
         以及"头是否还高于髋"。这两个是相对量，不受人在画面里的位置、
         离镜头远近、相机俯仰角影响，跨相机比包围盒稳得多。
    """

    def __init__(self, cfg):
        self.aspect_th = getattr(cfg, "fallback_aspect_thresh", 1.0)
        self.low_center = getattr(cfg, "fallback_low_center", 0.6)
        self.use_torso = bool(getattr(cfg, "geo_use_torso", True))
        self.tilt_th = getattr(cfg, "geo_tilt_thresh", 0.45)
        self.head_hip_th = getattr(cfg, "geo_head_hip_thresh", 0.18)
        self.min_conf = float(getattr(cfg, "kpt_min_conf", 0.15))
        self.use_box_fallback = bool(getattr(cfg, "geo_use_box_fallback", True))

    @staticmethod
    def _score_box_only(bbox, aspect_th: float, low_center: float) -> float:
        """关键点几乎全丢时，只用 YOLO 检测框判断"横躺/贴地"。"""
        if bbox is None or len(bbox) != 4:
            return 0.0
        x0, y0, x1, y1 = bbox
        bw = max(1e-3, float(x1) - float(x0))
        bh = max(1e-3, float(y1) - float(y0))
        aspect = bw / bh
        cy = (float(y0) + float(y1)) / 2.0
        s = 0.0
        if aspect > aspect_th:
            s = max(s, min(1.0, (aspect - aspect_th) / 0.8))
        if cy > low_center:
            s = max(s, min(1.0, (cy - low_center) / 0.3))
        return float(s)

    @staticmethod
    def _joint(kpts, idx, min_conf: float = 0.15):
        """取一个关节坐标：给定索引里取置信度最高的可见点，不可见返回 None。"""
        best, best_c = None, min_conf
        for i in idx:
            if kpts[i, 2] > best_c:
                best, best_c = (float(kpts[i, 0]), float(kpts[i, 1])), kpts[i, 2]
        return best

    def score(self, kpts: np.ndarray, bbox=None) -> float:
        """bbox: YOLO 检测框 (x0,y0,x1,y1)，归一化坐标；关键点不足时用它兜底。"""
        kpts = np.asarray(kpts, dtype=np.float32)
        vis = kpts[:, 2] > self.min_conf
        if vis.sum() < 5:
            # 背对镜头 / 身体出画 / 遮挡时关键点常不足 5 个，
            # 但检测框还在，用框的宽高比+中心高度继续判断，而不是直接判 0。
            return (self._score_box_only(bbox, self.aspect_th, self.low_center)
                    if self.use_box_fallback else 0.0)
        xs, ys = kpts[vis, 0], kpts[vis, 1]
        bw = xs.max() - xs.min()
        bh = max(1e-3, ys.max() - ys.min())
        aspect = bw / bh
        cy = (ys.min() + ys.max()) / 2.0

        # 1) 包围盒判据
        s_bbox = 0.0
        if aspect > self.aspect_th:
            s_bbox = max(s_bbox, min(1.0, (aspect - self.aspect_th) / 0.8))
        if cy > self.low_center:
            s_bbox = max(s_bbox, min(1.0, (cy - self.low_center) / 0.3))

        # 2) 躯干几何判据
        s_torso = 0.0
        if self.use_torso:
            sh = self._joint(kpts, [5, 6], self.min_conf)          # 肩中点
            hip = self._joint(kpts, [11, 12], self.min_conf)        # 髋中点
            head = self._joint(kpts, [0, 1, 2, 3, 4], self.min_conf)  # 头（鼻/眼/耳）
            if sh is not None and hip is not None:
                dx, dy = hip[0] - sh[0], hip[1] - sh[1]
                # 倾斜度：|dx| 占躯干线总长度的比例。竖直≈0，水平≈1
                tilt = abs(dx) / (abs(dx) + abs(dy) + 1e-6)
                s_tilt = min(1.0, max(0.0, (tilt - self.tilt_th) / (1.0 - self.tilt_th)))
                # 头相对髋的高度：站立时头明显高于髋(~0.3~0.45)，躺平后接近 0
                s_head = 0.0
                if head is not None:
                    head_above = hip[1] - head[1]
                    s_head = min(1.0, max(0.0, (self.head_hip_th - head_above) / self.head_hip_th))
                # 头项只在躯干确实倾斜时才加成，避免"弯腰低头"被误判成摔倒
                s_torso = min(1.0, 0.75 * s_tilt + 0.45 * s_head * s_tilt)

        return float(max(s_bbox, s_torso))


class FallClassifier:
    def __init__(self, cfg, device: str = "cpu"):
        self.cfg = cfg
        self.window = cfg.window_size
        self.stride = cfg.stride
        self.threshold = cfg.fall_threshold
        self.dim = cfg.input_dim            # 34
        self.buffer = FrameBuffer(self.window, self.stride, self.dim)

        self.backend = None
        self.device = device
        self.use_geometric = bool(getattr(cfg, "use_geometric", True))
        wpath = cfg.abs_lstm_weights
        if _torch_available():
            model, dev = load_lstm(wpath, input_dim=self.dim, device=device)
            if model is not None:
                self.backend = LstmClassifierBackend(model, dev)
                print(f"[FallClassifier] 已加载 LSTM 权重: {wpath}")
                if self.use_geometric:
                    print("[FallClassifier] 已启用几何融合：明显横躺/贴地时 max(LSTM, 几何) 兜底。")
            else:
                print(f"[FallClassifier] 未找到 LSTM 权重({wpath})，启用几何兜底模式（演示用，建议训练后替换）。")
        else:
            print("[FallClassifier] 未安装 torch，启用几何兜底模式。")
        self.fallback = GeometricFallback(cfg)
        self.current_score = 0.0
        self._lstm_score = 0.0     # 缓存最近一个窗口的 LSTM 分数（每 stride 帧才更新）
        # score_smooth 是"平滑程度"(0=不平滑, 越大越稳但响应越慢)。
        # 转成 EMA 里"新值权重"：new_w=1 表示完全不平滑。
        smooth = min(1.0, max(0.0, float(getattr(cfg, "score_smooth", 0.0))))
        self.new_w = 1.0 - smooth
        self._ema = 0.0
        # 分项分数（供诊断/实验导出，便于定位"识别不出"卡在哪一环）
        self.last_geo_score = 0.0
        self.last_lstm_score = 0.0

    @property
    def using_lstm(self) -> bool:
        return self.backend is not None

    def update(self, kpts: np.ndarray, t: float = 0.0, bbox=None) -> float:
        """
        kpts : (17, 3) 归一化关键点。
        bbox : YOLO 检测框 (x0,y0,x1,y1)，归一化；关键点稀疏时用于几何兜底。
        返回当前帧的摔倒概率。

        融合策略（use_geometric=True 时）：
          - LSTM 在新相机/房间上常认不出躺地（分数停在低位）；
          - 几何启发式对"横躺/贴地"很稳（躯干倾角 / 检测框宽高比 + 重心低）；
          - 取 max(LSTM, 几何)，保证不漏掉明显倒地。
        """
        vec = np.asarray(kpts, dtype=np.float32)[:, :2].reshape(self.dim)
        self.min_conf = float(getattr(self.cfg, "kpt_min_conf", 0.15))
        n_vis = int(np.count_nonzero(kpts[:, 2] > self.min_conf))

        # 只有"既没有关键点、也没有检测框"才算真正没人 → 立即归零。
        # 以前是 n_vis<4 就归零，导致背对镜头/身体出画时明明有人却被判 0。
        if n_vis < 3 and bbox is None:
            self._ema = 0.0
            self.current_score = 0.0
            self.last_geo_score = 0.0
            self.last_lstm_score = 0.0
            return 0.0

        geo_s = self.fallback.score(kpts, bbox) if self.use_geometric else 0.0
        if self.backend is not None:
            win = self.buffer.push(vec)
            if win is not None:
                self._lstm_score = self.backend.predict(win)
            raw = max(self._lstm_score, geo_s) if self.use_geometric else self._lstm_score
        else:
            # 没有 LSTM 权重：纯几何
            raw = geo_s
        # 分项记录（放在 LSTM 更新之后，保证是最新值）
        self.last_geo_score = geo_s
        self.last_lstm_score = self._lstm_score if self.backend is not None else 0.0

        # 可选 EMA 平滑（new_w=1 时等价于不平滑）
        if self.new_w >= 1.0:
            self.current_score = raw
        else:
            self._ema = self.new_w * raw + (1.0 - self.new_w) * self._ema
            self.current_score = self._ema
        return self.current_score


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False
