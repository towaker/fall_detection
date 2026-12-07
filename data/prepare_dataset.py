# -*- coding: utf-8 -*-
"""
数据准备第 2 步：把 extract_keypoints.py 产出的关键点 CSV，切成 LSTM 训练样本。

流程：
  1) 扫描 keypoints 目录下的所有 csv；
  2) 按"路径里的 fall / adl 字样"打整段粗标签（GMDCSA24 用文件夹名 Fall/ADL，
     UR_Fall 用文件名 fall-/adl-，统一大小写不敏感匹配）；
  3) 每个视频按滑窗(window/stride)切成若干样本，丢弃"大半帧都是空(没检测到人)"的窗口；
  4) 按"视频"做训练/验证划分（避免同一段视频的窗口同时进 train/val 造成数据泄漏）；
  5) 保存为 dataset.npz：train_x, train_y, val_x, val_y，以及同目录的 dataset_info.json。

用法：
    python data/prepare_dataset.py \
        --kp-dir ../datasets/UR_Fall/keypoints \
        --out model/weights/dataset.npz \
        --window 30 --stride 15
    # 一次性处理多个数据集：--kp-dir 可多次传入
    python data/prepare_dataset.py \
        --kp-dir ../datasets/UR_Fall/keypoints \
        --kp-dir ../datasets/GMDCSA24/keypoints \
        --out model/weights/dataset.npz
"""
import os
import sys
import json
import glob
import argparse
import numpy as np

# 让脚本能被 `python data/prepare_dataset.py` 直接运行：把项目根加入搜索路径。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.pose_detector import COCO_KPTS
from core.sliding_window import sliding_windows


def label_from_path(path: str):
    """根据路径推断整段标签：包含 'fall' -> 1(摔倒)，包含 'adl' -> 0(日常)。

    注意：只看【文件名】和【直接父目录】，不要看完整路径——
    否则父目录里若含 'fall'（如数据集根目录叫 UR_Fall）会把所有文件都误判成摔倒。
    """
    low = path.lower().replace("\\", "/")
    parts = low.split("/")
    base = parts[-1]                       # 文件名
    parent = parts[-2] if len(parts) >= 2 else ""   # 直接父目录
    if "fall" in base or "fall" in parent:
        return 1
    if "adl" in base or "adl" in parent:
        return 0
    return None


def load_csv_features(csv_path: str, normalize: bool = True):
    """读取一个关键点 csv，返回 (T, 34) 的特征矩阵（17 个关键点的 x,y，按 COCO 顺序）。

    normalize=True 时做"逐帧以人体中心为原点"的平移归一化：
      把每一帧所有可见关键点的坐标减去该帧的可见关键点均值（cx, cy）。
    这样去掉"人在画面哪个位置"的相机偏差，只保留姿态与相对运动，
    对跨数据集（UR_Fall vs GMDCSA24 相机视角不同）泛化很有帮助。
    注意：归一化只作用于 LSTM 输入特征；状态机用的"质心骤降"仍取原始检测坐标，不受影响。
    """
    # 列名：frame, k0_nose_x, k0_nose_y, k0_nose_c, ...
    x_cols = [f"k{i}_{nm}_x" for i, nm in enumerate(COCO_KPTS)]
    y_cols = [f"k{i}_{nm}_y" for i, nm in enumerate(COCO_KPTS)]
    c_cols = [f"k{i}_{nm}_c" for i, nm in enumerate(COCO_KPTS)]
    import pandas as pd
    df = pd.read_csv(csv_path)
    # 若列名不匹配（不同版本），按位置取：跳过第 0 列 frame，之后每 3 列一组
    if x_cols[0] not in df.columns:
        arr = df.values[:, 1:]            # 去掉 frame 列
        arr = arr.reshape(arr.shape[0], 17, 3)
        xy = np.concatenate([arr[:, :, 0], arr[:, :, 1]], axis=1)
        conf = arr[:, :, 2]
    else:
        xy = np.concatenate([df[x_cols].values, df[y_cols].values], axis=1)
        conf = df[c_cols].values
    feat = np.asarray(xy, dtype=np.float32)
    conf = np.asarray(conf, dtype=np.float32)

    if normalize:
        # 逐帧：可见点(c>0.2)的 x 均值、y 均值 作为该帧人体中心，整体平移
        vis = conf > 0.2                                   # (T, 17)
        xs = feat[:, 0:17]; ys = feat[:, 17:34]
        vx = np.where(vis, xs, np.nan)
        vy = np.where(vis, ys, np.nan)
        cx = np.nanmean(vx, axis=1, keepdims=True)          # (T,1)
        cy = np.nanmean(vy, axis=1, keepdims=True)
        cx = np.nan_to_num(cx, nan=0.0); cy = np.nan_to_num(cy, nan=0.0)
        feat[:, 0:17] = xs - cx
        feat[:, 17:34] = ys - cy
    return feat                          # (T, 34)


def build_windows(feat: np.ndarray, label: int, window: int, stride: int,
                  max_empty_ratio: float = 0.5):
    """
    对一个视频的特征序列切窗。
    返回样本数组 (n, window, 34) 与标签数组 (n,)。
    丢弃"空帧(全 0)超过一半"的窗口。
    """
    wins = sliding_windows(feat, window, stride)   # (n, window, 34)
    if wins.ndim == 3 and wins.shape[1] == window:
        pass
    else:
        wins = wins.reshape(-1, window, feat.shape[1])
    out_x, out_y = [], []
    for w in wins:
        # 空帧判定：某一帧的 34 维全为 0
        empty = np.all(w == 0, axis=1)
        if empty.mean() > max_empty_ratio:
            continue
        out_x.append(w)
        out_y.append(label)
    if not out_x:
        return np.empty((0, window, 34), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.stack(out_x), np.array(out_y, dtype=np.int64)


def prepare(kp_dirs, out_path, window, stride, val_ratio=0.2, seed=42, normalize=True):
    # 按视频收集窗口
    video_groups = {}   # video_key -> {"x":(n,W,34), "y":(n,)}
    skipped = 0
    for kp_dir in kp_dirs:
        for csv_path in sorted(glob.glob(os.path.join(kp_dir, "**", "*.csv"), recursive=True)):
            key = os.path.relpath(csv_path, kp_dir)
            lab = label_from_path(key)
            if lab is None:
                skipped += 1
                continue
            try:
                feat = load_csv_features(csv_path, normalize=normalize)
            except Exception as e:
                print(f"  [跳过] 读取失败 {csv_path}: {e}")
                skipped += 1
                continue
            if feat.shape[0] < window:
                # 太短的视频直接跳过
                continue
            x, y = build_windows(feat, lab, window, stride)
            if len(x) == 0:
                continue
            video_groups[key] = {"x": x, "y": y, "label": lab}

    if not video_groups:
        raise RuntimeError("没有可用样本，请检查 kp-dir 路径与标签匹配规则。")

    # 按标签分别做视频级划分，保证两类都有
    rng = np.random.default_rng(seed)
    train_keys, val_keys = [], []
    for lab in (0, 1):
        ks = [k for k, v in video_groups.items() if v["label"] == lab]
        rng.shuffle(ks)
        n_val = max(1, int(round(len(ks) * val_ratio)))
        val_keys += ks[:n_val]
        train_keys += ks[n_val:]

    def stack(keys):
        xs = np.concatenate([video_groups[k]["x"] for k in keys], axis=0)
        ys = np.concatenate([video_groups[k]["y"] for k in keys], axis=0)
        return xs, ys

    train_x, train_y = stack(train_keys)
    val_x, val_y = stack(val_keys)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y)

    info = {
        "window": window, "stride": stride, "input_dim": 34,
        "n_train": int(train_x.shape[0]), "n_val": int(val_x.shape[0]),
        "n_videos": len(video_groups), "skipped_csv": skipped,
        "train_videos": sorted(train_keys), "val_videos": sorted(val_keys),
    }
    with open(os.path.splitext(out_path)[0] + "_info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)

    print(f"\n数据集已保存: {out_path}")
    print(f"  训练样本: {info['n_train']}    验证样本: {info['n_val']}")
    print(f"  视频数: {info['n_videos']}    跳过 csv: {skipped}    归一化: {normalize}")
    return info


def main():
    ap = argparse.ArgumentParser(description="关键点 CSV -> LSTM 训练样本(npz)")
    ap.add_argument("--kp-dir", action="append", required=True,
                    help="关键点 csv 所在目录（可多次传入多个数据集）")
    ap.add_argument("--out", default="model/weights/dataset.npz", help="输出 npz 路径")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--no-normalize", action="store_true",
                    help="关闭逐帧坐标中心化（默认开启，去掉相机位置偏差）")
    args = ap.parse_args()
    prepare(args.kp_dir, args.out, args.window, args.stride, args.val_ratio,
            normalize=not args.no_normalize)


if __name__ == "__main__":
    main()
