"""训练单个模型 (单任务, 单 seed)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import build_dataloaders
from models import MODEL_REGISTRY
from utils import set_seed, get_device, evaluate, save_json


def train_one_run(
    model_name: str,
    t_out: int,
    seed: int,
    csv_path: str | Path,
    results_dir: str | Path = "results",
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 100000,  # 禁用早停: 跑满 epochs
    dropout: float = 0.2,
    device: torch.device | None = None,
):
    """训练一次 (单模型, 单任务, 单 seed).

    重要: 用 val MSE 选最佳 epoch, test 仅在 best-val epoch 推理一次.
    默认禁用早停 (patience 极大), 跑满全部 epochs.
    """
    set_seed(seed)
    device = device or get_device()
    print(f"\n=== {model_name} | t_out={t_out} | seed={seed} | device={device} ===")

    train_loader, val_loader, test_loader, feat_stats, target_stats, feat_cols = build_dataloaders(
        csv_path, t_in=90, t_out=t_out, batch_size=batch_size
    )

    model = MODEL_REGISTRY[model_name](n_features=len(feat_cols), t_out=t_out, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    criterion = nn.MSELoss()

    best_val_mse = float("inf")
    best_val_mae = float("inf")
    best_epoch = -1
    best_test_mse_at_best_val = None
    best_test_mae_at_best_val = None
    best_pred = None
    best_true = None
    no_improve = 0

    target_mean = float(target_stats.mean[0])
    target_std = float(target_stats.std[0])

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        train_losses = []
        for X, Y in train_loader:
            X = X.to(device)
            Y = Y.to(device)
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        train_loss = float(np.mean(train_losses))
        val_mse, val_mae, _, _ = evaluate(model, val_loader, device, target_mean, target_std)
        elapsed = time.time() - t0
        marker = ""
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_val_mae = val_mae
            best_epoch = epoch
            # 在 best-val 时一次性在 test 上推理 (不参与模型选择)
            test_mse, test_mae, pred_real, true_real = evaluate(
                model, test_loader, device, target_mean, target_std
            )
            best_test_mse_at_best_val = test_mse
            best_test_mae_at_best_val = test_mae
            best_pred = pred_real
            best_true = true_real
            no_improve = 0
            marker = " *"
        else:
            no_improve += 1

        print(
            f"epoch {epoch:3d}/{epochs} | train_loss(z)={train_loss:.4f} | "
            f"val_mse={val_mse:.2f} val_mae={val_mae:.2f} | {elapsed:.1f}s{marker}",
            flush=True,
        )
        if no_improve >= patience:
            print(f"早停: 连续 {patience} 轮无 val 提升")
            break

    print(
        f"best epoch={best_epoch} | val_mse={best_val_mse:.2f} val_mae={best_val_mae:.2f} | "
        f"test_mse={best_test_mse_at_best_val:.2f} test_mae={best_test_mae_at_best_val:.2f}"
    )

    task_tag = "short" if t_out == 90 else "long"
    results_dir = Path(results_dir)
    run_dir = results_dir / task_tag / model_name / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "model_name": model_name,
            "t_out": t_out,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_mse": best_val_mse,
            "best_val_mae": best_val_mae,
            "best_test_mse": best_test_mse_at_best_val,
            "best_test_mae": best_test_mae_at_best_val,
            "n_params": n_params,
            "epochs_run": epoch,
            "dropout": dropout,
            "weight_decay": weight_decay,
        },
        run_dir / "metrics.json",
    )
    np.save(run_dir / "pred.npy", best_pred)
    np.save(run_dir / "true.npy", best_true)
    return best_test_mse_at_best_val, best_test_mae_at_best_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), required=True)
    parser.add_argument("--t_out", type=int, default=90, choices=[90, 365])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=100000)
    parser.add_argument("--csv", default="data/daily_full.csv")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    train_one_run(
        model_name=args.model,
        t_out=args.t_out,
        seed=args.seed,
        csv_path=args.csv,
        results_dir=args.results_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
