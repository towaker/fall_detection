# -*- coding: utf-8 -*-
"""
决策层：多帧状态机（误报抑制的核心）。

状态迁移：
    站立(STANDING) --连续≥阈值--> 摔倒过程(FALLING) --倒地静止持续≥N秒--> 倒地静止(LYING) -> 触发告警
    任意状态 --连续低于阈值 recover_frames 帧--> 站立(STANDING) 复位

关键规则（对应需求文档）：
  - 只有进入"倒地静止"且持续 ≥ alert_hold_seconds 秒（默认 5 秒）才确认告警，
    避免弯腰、坐下、躺卧睡觉等被误判。
  - 连续低于阈值若干帧才复位，防止单帧抖动把"正在倒地"误清掉。
  - 连续检测不到人超过 max_missing_frames 帧，判定人离开画面并复位。

骤降沿闸门（drop_gate，降误报主力）：
  - 真摔倒 = "质心在短时间快速下降 + 翻倒"；慢慢坐下/躺沙发/睡觉只是静态横躺，没有骤降。
  - 开启后：必须在该次倒地过程中检测到"质心下降速度"超过阈值(drop_event)，
    才允许告警；否则只标记为倒地静止、不告警。
  - drop_y 由调用方传入（人体质心归一化高度，0=画面顶 1=底）；未提供时闸门自动失效，
    保证不破坏旧调用方式。
"""
import time

STANDING = 0
FALLING = 1
LYING = 2
_STATE_NAMES = {STANDING: "站立", FALLING: "摔倒过程", LYING: "倒地静止"}


class StateMachine:
    def __init__(self, threshold: float = 0.5, hold_seconds: float = 3.0,
                 recover_frames: int = 5, max_missing_frames: int = 8,
                 drop_gate_enabled: bool = False, drop_speed_thresh: float = 0.35,
                 drop_window: float = 0.6):
        self.threshold = threshold
        self.hold = hold_seconds
        self.recover_frames = recover_frames
        self.max_missing_frames = max_missing_frames
        self.drop_gate_enabled = drop_gate_enabled
        self.drop_speed_thresh = drop_speed_thresh
        self.drop_window = drop_window

        self.state = STANDING
        self._lying_acc = 0.0        # 累计"疑似倒地"时长（秒）
        self._alerted = False        # 本次倒地事件是否已告警（防止重复告警）
        self._below = 0              # 连续低于阈值的帧数
        self._missing = 0            # 连续检测不到人的帧数
        self._last_t = None

        # 骤降沿检测
        self._heights = []           # 最近若干帧的 (t, 质心高度y)
        self._drop_event = False     # 本次倒地事件内是否检测到骤降（一旦置位，本次事件内保持）
        self._saw_height = False     # 是否曾收到质心高度（没收到则闸门不生效）

    @property
    def state_name(self) -> str:
        return _STATE_NAMES[self.state]

    def reset(self):
        self.state = STANDING
        self._lying_acc = 0.0
        self._alerted = False
        self._below = 0
        self._missing = 0
        self._last_t = None
        self._drop_event = False
        # 注意：_heights / _saw_height 不在这里清空。
        # 质心历史必须在"非倒地"期间持续保留，否则一旦进入倒地才发现
        # 窗口里已没有"倒地前"的质心，骤降沿就永远检测不到。
        # 只有在"连续检测不到人（人离开画面）"的分支里才清空，避免跨人物污染。

    def _update_drop(self, drop_y: float, t: float):
        """根据质心高度更新骤降检测，必要时置位 self._drop_event。"""
        if drop_y is None:
            return
        self._saw_height = True
        self._heights.append((t, float(drop_y)))
        # 只保留最近 drop_window 秒
        cutoff = t - self.drop_window
        while self._heights and self._heights[0][0] < cutoff:
            self._heights.pop(0)
        if len(self._heights) >= 2:
            t_old, y_old = self._heights[0]
            dt_w = t - t_old
            if dt_w > 1e-3:
                speed = (drop_y - y_old) / dt_w   # 正值 = 质心向下移动（摔倒方向）
                if speed >= self.drop_speed_thresh:
                    self._drop_event = True

    def update(self, score: float, t: float = None, missing: bool = False, drop_y: float = None):
        """
        输入：
            score   : 当前帧摔倒概率（0~1）
            t       : 当前时间戳（秒）；不传则取系统时间
            missing : 本帧是否检测不到人
            drop_y  : 人体质心归一化高度（0 顶 1 底）；提供则启用骤降检测
        返回 (state_name, alert_triggered)
            alert_triggered 为 True 的那一帧应当触发一次告警。
        """
        if t is None:
            t = time.time()
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t

        # 更新骤降沿检测（无论当前状态都更新，确保下落过程能被捕获）
        self._update_drop(drop_y, t)

        # 1) 人离开画面
        if missing:
            self._missing += 1
            if self._missing >= self.max_missing_frames:
                self.reset()
                self._heights.clear()      # 人已离开，质心历史失效，清空避免污染后续
                self._saw_height = False
            return self.state_name, False

        # 有人
        self._missing = 0
        is_fall = score >= self.threshold

        if is_fall:
            self._below = 0
            if self.state == STANDING:
                self.state = FALLING
                self._lying_acc = 0.0
                self._alerted = False
                # _drop_event 已在"回到站立"的 reset() 中清零；
                # 本帧顶部已先跑过 _update_drop，会用"倒地前"保留的质心历史
                # 判断是否出现骤降，这里无需再处理。
            self._lying_acc += dt
            if self._lying_acc >= self.hold and not self._alerted:
                # 骤降沿闸门：若开启且本事件内有收到质心高度、却没检测到骤降 -> 不告警
                if self.drop_gate_enabled and self._saw_height and not self._drop_event:
                    self.state = LYING
                    return self.state_name, False
                self.state = LYING
                self._alerted = True
                return self.state_name, True
            return self.state_name, False
        else:
            # 暂时不倒地：连续足够多帧低于阈值才复位，避免抖动
            self._below += 1
            if self._below >= self.recover_frames:
                self.reset()
            return self.state_name, False
