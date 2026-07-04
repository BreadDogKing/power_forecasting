"""数据预处理: 从原始分钟级 txt 生成按天汇总的 train.csv / test.csv。

处理规则(来自作业说明):
- Global_active_power, Global_reactive_power, Sub_metering_1, Sub_metering_2 按天取总和
- Voltage, Global_intensity 按天取平均
- Sub_metering_3 也按天取总和 (与 SM1/SM2 同性质)
- 缺失值('?' 字符)线性插值
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW_TXT_NAME = "household_power_consumption.txt"
COLS = [
    "Date",
    "Time",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
SUM_COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
MEAN_COLS = ["Voltage", "Global_intensity"]


def extract_zip(zip_path: Path, out_dir: Path) -> Path:
    """解压原始 zip, 返回 txt 路径."""
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / RAW_TXT_NAME
    if txt_path.exists():
        return txt_path
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    return txt_path


def load_minute_data(txt_path: Path) -> pd.DataFrame:
    """读取分钟级数据, 解析时间索引, 处理缺失值."""
    print(f"读取原始文件: {txt_path}")
    df = pd.read_csv(
        txt_path,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )
    df.columns = COLS
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], dayfirst=True)
    df = df.set_index("datetime").sort_index()
    df = df.drop(columns=["Date", "Time"])
    df = df.astype(np.float32)
    n_missing_before = df.isna().sum().sum()
    df = df.interpolate(method="time").ffill().bfill()
    print(f"缺失值处理: {n_missing_before} 个 -> 0")
    return df


def aggregate_daily(minute_df: pd.DataFrame) -> pd.DataFrame:
    """按天汇总: SUM_COLS 求和, MEAN_COLS 求平均."""
    daily = pd.DataFrame(index=minute_df.resample("D").size().index)
    daily[SUM_COLS] = minute_df[SUM_COLS].resample("D").sum()
    daily[MEAN_COLS] = minute_df[MEAN_COLS].resample("D").mean()
    daily = daily.dropna()
    print(f"按天汇总后样本数: {len(daily)} 天")
    print(f"时间范围: {daily.index.min().date()} ~ {daily.index.max().date()}")
    return daily


def split_train_test(daily: pd.DataFrame, test_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按时间顺序划分 train / test."""
    n = len(daily)
    n_test = int(n * test_ratio)
    train = daily.iloc[:-n_test].copy()
    test = daily.iloc[-n_test:].copy()
    print(f"划分: train {len(train)} 天, test {len(test)} 天")
    print(f"train: {train.index.min().date()} ~ {train.index.max().date()}")
    print(f"test:  {test.index.min().date()} ~ {test.index.max().date()}")
    return train, test


def add_time_features(daily: pd.DataFrame) -> pd.DataFrame:
    """添加周期性时间特征 + lag/rolling 统计特征.

    新增特征 (针对目标 Global_active_power):
    - dayofyear_sin/cos, month_sin/cos: 周期编码
    - lag_1/7/30: 1/7/30 天前的目标值
    - rolling_mean_7/30: 7/30 天滑动均值
    - rolling_std_7/30: 7/30 天滑动方差
    """
    out = daily.copy()
    doy = out.index.dayofyear.values
    out["dayofyear_sin"] = np.sin(2 * np.pi * doy / 365.0)
    out["dayofyear_cos"] = np.cos(2 * np.pi * doy / 365.0)
    out["month_sin"] = np.sin(2 * np.pi * out.index.month.values / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out.index.month.values / 12.0)

    target = out["Global_active_power"]
    out["lag_1"] = target.shift(1)
    out["lag_7"] = target.shift(7)
    out["lag_30"] = target.shift(30)
    out["rolling_mean_7"] = target.shift(1).rolling(7).mean()
    out["rolling_mean_30"] = target.shift(1).rolling(30).mean()
    out["rolling_std_7"] = target.shift(1).rolling(7).std()
    out["rolling_std_30"] = target.shift(1).rolling(30).std()
    # 滑动窗口前几行有 NaN, 用列均值填充 (避免破坏样本数量)
    for col in ["lag_1", "lag_7", "lag_30", "rolling_mean_7", "rolling_mean_30", "rolling_std_7", "rolling_std_30"]:
        out[col] = out[col].bfill().fillna(out[col].mean())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zip_path",
        type=str,
        default=r"C:\Users\Administrator\Downloads\individual+household+electric+power+consumption.zip",
    )
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--test_ratio", type=float, default=0.2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_path = extract_zip(Path(args.zip_path), out_dir / "raw")
    minute_df = load_minute_data(txt_path)
    daily_df = aggregate_daily(minute_df)
    daily_df = add_time_features(daily_df)

    train_df, test_df = split_train_test(daily_df, test_ratio=args.test_ratio)

    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    full_path = out_dir / "daily_full.csv"
    train_df.to_csv(train_path)
    test_df.to_csv(test_path)
    daily_df.to_csv(full_path)
    print(f"\n已保存:")
    print(f"  {train_path} ({len(train_df)} 行)")
    print(f"  {test_path} ({len(test_df)} 行)")
    print(f"  {full_path} ({len(daily_df)} 行)")

    print("\n训练集前 5 行:")
    print(train_df.head())
    print("\n统计描述 (训练集):")
    print(train_df.describe().T)


if __name__ == "__main__":
    main()
