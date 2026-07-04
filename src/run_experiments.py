"""批量运行所有实验: 3 模型 × 2 任务 × N seeds."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train import train_one_run

DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_MODELS = ["lstm", "transformer", "cnn_transformer"]
DEFAULT_T_OUTS = [90, 365]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--t_outs", type=int, nargs="+", default=DEFAULT_T_OUTS)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--csv", default="data/daily_full.csv")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    total = len(args.models) * len(args.t_outs) * len(args.seeds)
    print(f"将运行 {total} 个实验 (models={args.models}, t_outs={args.t_outs}, seeds={args.seeds})")
    t_start = time.time()
    idx = 0
    for t_out in args.t_outs:
        for model in args.models:
            for seed in args.seeds:
                idx += 1
                print(f"\n>>> 进度 {idx}/{total}, 累计 {(time.time() - t_start) / 60:.1f} 分钟")
                train_one_run(
                    model_name=model,
                    t_out=t_out,
                    seed=seed,
                    csv_path=args.csv,
                    results_dir=args.results_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                )
    print(f"\n全部完成, 总耗时 {(time.time() - t_start) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
