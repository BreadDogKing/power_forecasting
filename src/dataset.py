"""数据集与 DataLoader.

样本构造 (sliding window):
- 每个样本: input (T_in=90 天, F 个特征) + target (T_out 天的 Global_active_power)
- 短期任务: T_out = 90; 长期任务: T_out = 365
- 训练/测试按样本起点的时间顺序 80/20 划分 (避免数据泄露)

归一化:
- 输入特征用训练集统计量做 z-score
- 目标 (Global_active_power) 单独做 z-score, 反归一化后再算 MSE/MAE
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

TARGET_COL = "Global_active_power"
DEFAULT_FEATURE_COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "dayofyear_sin",
    "dayofyear_cos",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_7",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30",
    "rolling_std_7",
    "rolling_std_30",
]


@dataclass
class NormStats:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "NormStats":
        return cls(arr.mean(axis=0), arr.std(axis=0) + 1e-8)


def load_daily(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    return df


def make_samples(
    values: np.ndarray,
    target_idx: int,
    t_in: int = 90,
    t_out: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """生成滑动窗口样本.

    Args:
        values: (T, F) 全特征矩阵
        target_idx: 目标列 (Global_active_power) 的索引
        t_in, t_out: 输入/输出长度

    Returns:
        X: (N, t_in, F), Y: (N, t_out)
    """
    T = values.shape[0]
    window = t_in + t_out
    if T < window:
        raise ValueError(f"序列长度 {T} 不足, 需要至少 {window}")
    n_samples = T - window + 1
    X = np.empty((n_samples, t_in, values.shape[1]), dtype=np.float32)
    Y = np.empty((n_samples, t_out), dtype=np.float32)
    for i in range(n_samples):
        X[i] = values[i : i + t_in]
        Y[i] = values[i + t_in : i + t_in + t_out, target_idx]
    return X, Y


class PowerDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.Y = torch.from_numpy(Y)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]


def build_dataloaders(
    csv_path: str | Path,
    t_in: int = 90,
    t_out: int = 90,
    feature_cols: list[str] | None = None,
    batch_size: int = 32,
    train_ratio: float = 0.8,
    val_ratio_within_train: float = 0.15,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, NormStats, NormStats, list[str]]:
    """构建 train/val/test DataLoader.

    划分逻辑:
    - 总样本按时间顺序 80/20 分 (train_val / test)
    - train_val 内部再按时间尾部 val_ratio_within_train 切 val
    - 归一化统计量仅来自 train (不含 val/test)

    返回: (train_loader, val_loader, test_loader, feat_stats, target_stats, feature_cols)
    """
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURE_COLS
    df = load_daily(csv_path)
    values = df[feature_cols].to_numpy(dtype=np.float32)
    target_idx = feature_cols.index(TARGET_COL)

    X_all, Y_all = make_samples(values, target_idx, t_in, t_out)
    n_total = len(X_all)
    n_train_val = int(n_total * train_ratio)
    n_train = int(n_train_val * (1 - val_ratio_within_train))

    print(f"[dataset] 总样本 {n_total} | train {n_train} | val {n_train_val - n_train} | test {n_total - n_train_val}")
    print(f"[dataset] 输入窗口 {t_in} 天, 输出窗口 {t_out} 天")

    X_trainval_raw, Y_trainval_raw = X_all[:n_train_val], Y_all[:n_train_val]
    X_test_raw, Y_test_raw = X_all[n_train_val:], Y_all[n_train_val:]
    X_train_raw, Y_train_raw = X_trainval_raw[:n_train], Y_trainval_raw[:n_train]
    X_val_raw, Y_val_raw = X_trainval_raw[n_train:], Y_trainval_raw[n_train:]

    # 归一化统计量仅来自训练集
    feat_stats = NormStats.from_array(X_train_raw.reshape(-1, X_train_raw.shape[-1]))
    target_stats = NormStats.from_array(Y_train_raw.reshape(-1, 1))

    def norm_X(arr):
        return (arr - feat_stats.mean) / feat_stats.std

    def norm_Y(arr):
        return (arr - target_stats.mean[0]) / target_stats.std[0]

    train_ds = PowerDataset(norm_X(X_train_raw), norm_Y(Y_train_raw))
    val_ds = PowerDataset(norm_X(X_val_raw), norm_Y(Y_val_raw))
    test_ds = PowerDataset(norm_X(X_test_raw), norm_Y(Y_test_raw))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, feat_stats, target_stats, feature_cols


if __name__ == "__main__":
    csv = Path(__file__).resolve().parent.parent / "data" / "daily_full.csv"
    train_loader, val_loader, test_loader, feat_stats, target_stats, feats = build_dataloaders(
        csv, t_in=90, t_out=90, batch_size=16
    )
    print(f"\n短期任务 (t_out=90):")
    print(f"  train batches: {len(train_loader)}, val batches: {len(val_loader)}, test batches: {len(test_loader)}")
    print(f"  特征数: {len(feats)}")
    xb, yb = next(iter(train_loader))
    print(f"  X: {xb.shape}, Y: {yb.shape}")

    train_loader, val_loader, test_loader, _, _, _ = build_dataloaders(
        csv, t_in=90, t_out=365, batch_size=16
    )
    print(f"\n长期任务 (t_out=365):")
    print(f"  train batches: {len(train_loader)}, val batches: {len(val_loader)}, test batches: {len(test_loader)}")
    xb, yb = next(iter(train_loader))
    print(f"  X: {xb.shape}, Y: {yb.shape}")
    print(f"\n目标列 {TARGET_COL} 训练集统计: mean={target_stats.mean[0]:.4f}, std={target_stats.std[0]:.4f}")
