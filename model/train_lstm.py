# -*- coding: utf-8 -*-
"""
LSTM 训练 + 评估 + 保存权重。

输入：data/prepare_dataset.py 产出的 dataset.npz（train_x, train_y, val_x, val_y）
输出：model/weights/lstm_fall.pt（训练好的权重，供 core.FallClassifier 加载）

评估指标：准确率 / 精确率 / 召回率 / F1 / 误报率(FPR) / 告警平均延迟(秒, 估算)。

用法：
    python model/train_lstm.py --data model/weights/dataset.npz \
        --out model/weights/lstm_fall.pt --epochs 50 --batch 64

说明：本机有 GPU 会自动用 cuda；没有则 cpu（速度慢些但能跑）。
"""
import os
import sys
import argparse
import numpy as np

# 让脚本能被 `python model/train_lstm.py` 直接运行：把项目根加入搜索路径。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from core.lstm_model import FallLSTM
from core.cancel import check


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / max(1, tp + fp + tn + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    fpr = fp / max(1, fp + tn)
    return {
        "accuracy": acc, "precision": precision, "recall": recall,
        "f1": f1, "fpr": fpr, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def augment(xb):
    """训练期轻量增广：水平翻转(x->1-x) + 小高斯噪声，提升跨数据集泛化。"""
    # xb: (batch, seq, 34)，前 17 列为 x，后 17 列为 y
    x = xb.clone()
    if x.shape[0] > 0 and torch.rand(1).item() < 0.5:
        x[..., 0:17] = -x[..., 0:17]          # 翻转 x（中心化后对称）
    noise = torch.randn_like(x) * 0.01
    return x + noise


def estimate_latency(window, stride, fps=30.0, hold=3.0):
    """告警延迟估算（秒）：状态机需要 hold 秒持续 + 一个窗口步长的感知延迟。"""
    return hold + (stride / fps)


def train(args, cancel_event=None):
    """训练 LSTM。

    cancel_event：网页端「停止训练」传入的取消信号；命令行调用不传，行为不变。
    epoch / batch 边界检查，取消时抛 Cancelled，不保存权重、不返回指标。
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 固定随机种子，保证可复现（否则小验证集上每次指标波动很大）
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    d = np.load(args.data)
    train_x, train_y = d["train_x"], d["train_y"]
    val_x, val_y = d["val_x"], d["val_y"]
    print(f"训练样本 {train_x.shape[0]}  验证样本 {val_x.shape[0]}  窗口 {train_x.shape[1]} 维 {train_x.shape[2]}")

    train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y).float())
    val_ds = TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y).float())
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    model = FallLSTM(input_dim=train_x.shape[2], hidden_dim=args.hidden).to(device)
    # 类别加权（默认关闭）：摔倒是少数类，开启可提高正样本权重以增强召回，
    # 但会降低精确率/抬高 FPR——对"降误报"目标通常得不偿失，故默认关。
    # 注意：模型 forward 内部已做 sigmoid 输出概率，这里用 BCELoss(reduction='none')
    #       + 逐样本加权（BCELoss 不接受 pos_weight 参数，故手动加权）。
    pos = float((train_y == 1).sum()); neg = float((train_y == 0).sum())
    pos_weight = torch.tensor([neg / max(1.0, pos)], device=device)  # 正样本权重
    criterion = nn.BCELoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = None
    if args.scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-5, verbose=True)

    best_f1 = -1.0
    best_state = None
    epochs_no_improve = 0
    for epoch in range(1, args.epochs + 1):
        check(cancel_event)          # epoch 边界：点停止后最多再跑完当前一轮
        model.train()
        loss_sum = 0.0
        for xb, yb in train_loader:
            check(cancel_event)      # batch 边界：大训练集上响应更快
            xb, yb = xb.to(device), yb.to(device)
            if args.augment:
                xb = augment(xb)                   # 训练期增广（默认关）
            optimizer.zero_grad()
            out = model(xb)
            loss_per = criterion(out, yb)          # (batch,)
            if args.class_weight:
                w = (yb > 0.5).float() * (pos_weight - 1.0) + 1.0   # 正样本乘 pos_weight
                loss = (loss_per * w).mean()
            else:
                loss = loss_per.mean()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * xb.size(0)
        train_loss = loss_sum / max(1, len(train_loader.dataset))

        # 验证（不增广）
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                p = model(xb).cpu().numpy()
                preds.append((p >= 0.5).astype(int))
                gts.append(yb.numpy().astype(int))
        preds = np.concatenate(preds); gts = np.concatenate(gts)
        m = compute_metrics(gts, preds)
        if scheduler is not None:
            scheduler.step(m["f1"])
        print(f"Epoch {epoch:03d} | 训练损失 {train_loss:.4f} | "
              f"Val  acc={m['accuracy']:.3f} pre={m['precision']:.3f} "
              f"rec={m['recall']:.3f} f1={m['f1']:.3f} fpr={m['fpr']:.3f}")

        if m["f1"] > best_f1 + 1e-4:
            best_f1 = m["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"  [早停] 验证 F1 连续 {args.patience} 轮未提升，停止训练。")
                break

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_f1 = m["f1"]

    # 保存最优权重（带超参，便于 load_lstm 自动重建网络）
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "hidden_dim": args.hidden,
        "num_layers": 2,
        "input_dim": train_x.shape[2],
    }, args.out)
    print(f"\n已保存最优权重 (best_f1={best_f1:.3f}, hidden={args.hidden}): {args.out}")

    # 最终在验证集上再算一遍指标，给出报告
    model.load_state_dict(best_state)
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            p = model(xb.to(device)).cpu().numpy()
            preds.append((p >= 0.5).astype(int))
            gts.append(yb.numpy().astype(int))
    preds = np.concatenate(preds); gts = np.concatenate(gts)
    m = compute_metrics(gts, preds)
    lat = estimate_latency(train_x.shape[1], args.stride)
    print("\n================ 验证集最终评估 ================")
    print(f"  准确率 Accuracy : {m['accuracy']:.4f}")
    print(f"  精确率 Precision: {m['precision']:.4f}")
    print(f"  召回率 Recall   : {m['recall']:.4f}")
    print(f"  F1             : {m['f1']:.4f}")
    print(f"  误报率 FPR     : {m['fpr']:.4f}")
    print(f"  混淆矩阵 TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}")
    print(f"  告警平均延迟(估算): {lat:.2f} 秒")
    print("===============================================")
    # 返回指标，供网页端"一键训练"展示（命令行运行时返回值被忽略，不影响原行为）
    return dict(m, latency=lat)


def main():
    ap = argparse.ArgumentParser(description="训练摔倒检测 LSTM")
    ap.add_argument("--data", default="model/weights/dataset.npz", help="dataset.npz 路径")
    ap.add_argument("--out", default="model/weights/lstm_fall.pt", help="输出权重路径")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128, help="LSTM 隐藏维度")
    ap.add_argument("--patience", type=int, default=12, help="早停耐心（验证F1轮数）")
    ap.add_argument("--class-weight", action="store_true", help="开启类别加权（默认关：加权会抬高FPR）")
    ap.add_argument("--augment", action="store_true", help="开启训练期增广（默认关：小数据集易过正则）")
    ap.add_argument("--scheduler", action="store_true", help="开启学习率调度（默认关：保持简单稳定）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（保证可复现）")
    ap.add_argument("--stride", type=int, default=15, help="仅用于延迟估算")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
