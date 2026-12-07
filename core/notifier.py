# -*- coding: utf-8 -*-
"""
远程告警推送（企业微信群机器人 → 家属手机）。

为什么用企业微信群机器人：
  - 免费、无需实名认证、无需公众号认证；个人手机号即可注册企业微信
  - 一个 HTTPS POST 就发，比第三方推送平台少一层中转，告警内容不经过外部 SaaS
  - text 消息支持 @所有人，家属手机会强提醒（不是静默通知）

怎么开通（约 3 分钟，只办一次）：
  1) 用个人手机号注册企业微信 https://work.weixin.qq.com/（不需要企业营业执照）
  2) 建一个【内部群】（比如"老人安全告警"），家属装企业微信并加入企业；外部群不支持
  3) 群聊右上角「…」→「消息推送」（v4.1.41 起「群机器人」已改名，5.x 叫「自定义消息推送」）
     → 添加 → 填名称保存 → 复制页面显示的 Webhook 地址
  4) 把地址填进 config.yaml 的 notify.wecom_webhooks，或设环境变量
     FALLDET_WECOM_WEBHOOK（多个群用英文逗号分隔）

⚠️ Webhook 地址等于"往群里发消息的钥匙"，泄露后别人能拿它发垃圾消息。
   绝不提交到 GitHub / 公开仓库，优先用环境变量。

家属端说明：消息落在企业微信群里。家属装企业微信 App 即可收；
也可在企业微信里开启"微信接收消息"（微信插件），用普通微信接收群消息。

接口文档：https://developer.work.weixin.qq.com/document/path/91770
  - text.content 最长 2048 字节、UTF-8；mentioned_list 支持 "@all"
  - 返回 {"errcode":0,"errmsg":"ok"}；每个机器人限 20 条/分钟
  （本模块的 60 秒防轰炸去抖天然满足该限制）
"""
import os
import time
import threading
from urllib.parse import urlparse, parse_qs

import requests

_TIMEOUT = 8          # 单次请求超时秒数；daemon 线程卡住也不会拖住进程
_WECOM_HOST = "qyapi.weixin.qq.com"

# 常见错误码中文提示，方便从 /api/notify/status 里一眼看出问题
_ERROR_HINT = {
    93000: "webhook 地址无效或机器人已被移除，请到群设置里重新复制",
    45009: "接口调用超过频率限制（每个机器人 20 条/分钟），请调大 min_interval_seconds",
    40058: "请求参数不合法（检查 msgtype / content / mentioned_list）",
    -1: "系统繁忙，稍后可重试",
}


def _env(key: str) -> str:
    return os.environ.get(key, "").strip()


def _key_tail(webhook: str) -> str:
    """只取 webhook 里 key 参数的后 4 位，供状态接口展示，绝不返回完整地址。"""
    try:
        key = parse_qs(urlparse(webhook).query).get("key", [""])[0]
        return key[-4:] if key else webhook[-4:]
    except Exception:
        return webhook[-4:]


class WeComBotNotifier:
    """一个 Webhook 对应一个群。可配置多个群同时推送。"""

    def __init__(self, webhook: str, at_all: bool = True, at_mobiles=None):
        self.webhook = (webhook or "").strip()
        self.at_all = bool(at_all)
        self.at_mobiles = [str(m).strip() for m in (at_mobiles or []) if str(m).strip()]
        self.ok_count = 0
        self.fail_count = 0
        self.last_error = ""

    def is_ready(self) -> bool:
        # 只接受官方域名，避免误填/被改成任意地址
        try:
            u = urlparse(self.webhook)
            return (u.scheme == "https" and u.hostname == _WECOM_HOST
                    and "/webhook/send" in u.path and "key=" in (u.query or ""))
        except Exception:
            return False

    def send(self, title: str, body: str) -> bool:
        if not self.is_ready():
            self.last_error = "Webhook 地址不合法（必须是 https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=...）"
            return False
        text = {"content": f"{title}\n{body}"}
        if self.at_all:
            text["mentioned_list"] = ["@all"]
        if self.at_mobiles:
            text["mentioned_mobile_list"] = self.at_mobiles
        try:
            r = requests.post(self.webhook, json={"msgtype": "text", "text": text},
                              timeout=_TIMEOUT)
            data = r.json() if getattr(r, "content", True) else {}
            code = data.get("errcode")
            ok = r.ok and code == 0
            if not ok:
                hint = _ERROR_HINT.get(code, "")
                self.last_error = f"errcode={code} {hint} | 原始返回: {str(data)[:160]}".strip()
        except Exception as e:                       # 网络异常也不许影响主流程
            self.fail_count += 1
            self.last_error = f"{type(e).__name__}: {e}"
            print(f"[推送] 企业微信发送失败: {self.last_error}")
            return False
        if ok:
            self.ok_count += 1
            self.last_error = ""
        else:
            self.fail_count += 1
            print(f"[推送] 企业微信返回失败: {self.last_error}")
        return ok


_SOURCE_DESC = {"camera": "实时摄像头", "video": "视频文件", "web": "网页端"}


class NotifierHub:
    """把一次告警分发到所有已配置的群；带全局防轰炸去抖。
    全局单例使用（见 get_notifier），保证去抖计数跨 GUI/CLI/网页会话统一生效。
    """

    def __init__(self, notify_cfg: dict):
        notify_cfg = notify_cfg or {}
        self.enabled = bool(notify_cfg.get("enabled", False))
        self.min_interval = max(0.0, float(notify_cfg.get("min_interval_seconds", 60)))
        urls = list(notify_cfg.get("wecom_webhooks") or [])
        urls += [u.strip() for u in _env("FALLDET_WECOM_WEBHOOK").split(",") if u.strip()]
        # 去重保序：同一个群不重复推
        seen, uniq = set(), []
        for u in urls:
            u = (u or "").strip()
            if u and u not in seen:
                seen.add(u)
                uniq.append(u)
        self.at_all = bool(notify_cfg.get("wecom_at_all", True))
        self.at_mobiles = list(notify_cfg.get("wecom_at_mobiles") or [])
        self.notifiers = [WeComBotNotifier(u, self.at_all, self.at_mobiles) for u in uniq]
        self._lock = threading.Lock()
        self._last_sent = 0.0
        self._suppressed = 0

    @property
    def ready(self) -> list:
        return [n for n in self.notifiers if n.is_ready()] if self.enabled else []

    def has_channel(self) -> bool:
        return bool(self.ready)

    @staticmethod
    def _format(ev: dict):
        title = "⚠️ 摔倒告警 · 请立即确认老人情况"
        src = ev.get("source", "")
        lines = [
            f"时间：{ev.get('time', '')}",
            f"来源：{_SOURCE_DESC.get(src, src or '监控')}",
            f"状态：{ev.get('state', '倒地静止')}",
            f"置信度：{ev.get('score', 0)}",
            f"倒地时段：{ev.get('start_sec', 0)}s ~ {ev.get('end_sec', 0)}s",
        ]
        if ev.get("extra"):
            lines.append(ev["extra"])
        lines.append("（系统自动发送；若为误报请忽略，并在网页端调高告警阈值）")
        return title, "\n".join(lines)

    def notify_fall(self, ev: dict) -> dict:
        """异步推送一次摔倒事件。返回 {"sent": [...], "suppressed": bool}。"""
        targets = self.ready
        if not targets:
            return {"sent": [], "suppressed": False}

        now = time.time()
        with self._lock:
            if now - self._last_sent < self.min_interval:
                self._suppressed += 1
                print(f"[推送] 距上次推送不足 {self.min_interval:.0f} 秒，本次已抑制"
                      f"（累计抑制 {self._suppressed} 次）")
                return {"sent": [], "suppressed": True}
            self._last_sent = now

        title, body = self._format(ev)
        for n in targets:
            # daemon 线程：进程退出不必等推送；网络卡死只影响自己
            threading.Thread(target=n.send, args=(title, body),
                             daemon=True, name="notify-wecom").start()
        return {"sent": [f"企业微信群×{len(targets)}"], "suppressed": False}

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "channel": "企业微信群机器人",
            "ready_webhooks": len(self.ready),
            "at_all": self.at_all,
            "min_interval": self.min_interval,
            "suppressed": self._suppressed,
            # 只露 key 后 4 位，绝不把含 key 的完整 webhook 暴露给接口
            "detail": [{"key_tail": _key_tail(n.webhook), "ready": n.is_ready(),
                        "ok": n.ok_count, "fail": n.fail_count,
                        "last_error": n.last_error} for n in self.notifiers],
        }


_HUB = None
_HUB_CFG = None
_HUB_LOCK = threading.Lock()


def get_notifier(cfg):
    """按配置拿全局唯一 NotifierHub；配置对象换了（热更新/换权重）就重建。"""
    global _HUB, _HUB_CFG
    key = id(cfg) if cfg is not None else None
    with _HUB_LOCK:
        if _HUB is None or _HUB_CFG != key:
            _HUB = NotifierHub(getattr(cfg, "notify", {}) or {})
            _HUB_CFG = key
        return _HUB


def reset_notifier():
    """配置热更新后调用，强制下次重建 hub。"""
    global _HUB, _HUB_CFG
    with _HUB_LOCK:
        _HUB = None
        _HUB_CFG = None
