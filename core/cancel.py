# -*- coding: utf-8 -*-
"""
训练取消信号的公共协议（放在 core 层：纯 Python，无 GUI / 无 Web 依赖）。

为什么单独放一个文件：
    webapp/train_service.py 会 import data/extract_keypoints.py 和 model/train_lstm.py，
    如果这两个脚本反过来 import webapp，就会形成循环依赖。把"取消异常 + 检查函数"
    放在最底层的 core，三边都能安全引用，命令行单独跑这两个脚本也不受影响。

工作方式：
    1) 上层创建一个 threading.Event()，用户点「停止训练」时调用 event.set()；
    2) 耗时循环（逐视频、逐帧、逐 epoch）在安全边界调用 check(event)；
    3) check 发现已置位就抛 Cancelled，训练线程捕获后走"已停止"分支，
       绝不备份/替换线上权重，也不重载在线推理会话。

这样是"协作式取消"而不是强杀线程：当前这一帧/这一步会正常跑完再退出，
不会出现写了一半的 CSV 或半截权重文件。
"""


class Cancelled(Exception):
    """用户主动停止训练。

    必须和"训练失败"分开处理：取消不是错误，不该打印 traceback，
    也不该把 error 字段写给前端吓人。
    """
    pass


def check(cancel_event):
    """在耗时循环的边界调用；cancel_event 为 None 时几乎零开销。

    cancel_event 可以是 threading.Event，也可以是任何实现了 is_set() 的对象。
    """
    if cancel_event is not None and cancel_event.is_set():
        raise Cancelled("用户已停止训练")
