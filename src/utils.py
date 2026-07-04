"""通用工具: 评估指标, seed, 设备, 保存/加载."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, loader, device, target_mean, target_std):
    """评估模型, 返回反归一化后的 MSE / MAE."""
    model.eval()
    all_pred, all_true = [], []
    for X, Y in loader:
        X = X.to(device)
        Y = Y.to(device)
        pred = model(X)
        all_pred.append(pred.cpu())
        all_true.append(Y.cpu())
    pred = torch.cat(all_pred, dim=0).numpy()
    true = torch.cat(all_true, dim=0).numpy()
    pred_real = pred * target_std + target_mean
    true_real = true * target_std + target_mean
    mse = float(np.mean((pred_real - true_real) ** 2))
    mae = float(np.mean(np.abs(pred_real - true_real)))
    return mse, mae, pred_real, true_real


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
