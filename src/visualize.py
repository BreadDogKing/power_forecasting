"""结果汇总与可视化.

读取 results/<task>/<model>/seed*/metrics.json 和 pred/true 数组,
- 计算 mean ± std
- 画预测 vs Ground Truth 对比图 (每个任务, 每个模型, 选一个代表 seed)
- 画三模型对比图
- 输出汇总 markdown 表格
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 中文字体配置: Windows 优先 Microsoft YaHei / SimHei
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from utils import load_json, save_json

TASK_NAMES = {"short": "短期预测 (90 天)", "long": "长期预测 (365 天)"}


def collect_metrics(results_dir: Path) -> dict:
    """收集每个 task/model 下所有 seed 的 MSE/MAE.

    同时计算 ensemble 指标: 把 5 个 seed 的 pred.npy 平均后再算 MSE/MAE.
    """
    summary = {}
    for task_dir in sorted(results_dir.iterdir()) if results_dir.exists() else []:
        if not task_dir.is_dir():
            continue
        task = task_dir.name
        summary.setdefault(task, {})
        for model_dir in sorted(task_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            model = model_dir.name
            mses, maes = [], []
            pred_stack = []  # for ensemble
            true_ref = None
            for seed_dir in sorted(model_dir.iterdir()):
                mfile = seed_dir / "metrics.json"
                if not mfile.exists():
                    continue
                m = load_json(mfile)
                # 兼容 v1 (best_mse) 和 v2 (best_test_mse)
                mse_val = m.get("best_test_mse", m.get("best_mse"))
                mae_val = m.get("best_test_mae", m.get("best_mae"))
                mses.append(mse_val)
                maes.append(mae_val)
                pred_path = seed_dir / "pred.npy"
                true_path = seed_dir / "true.npy"
                if pred_path.exists() and true_path.exists():
                    pred = np.load(pred_path)
                    true_arr = np.load(true_path)
                    pred_stack.append(pred)
                    if true_ref is None:
                        true_ref = true_arr
            if mses:
                entry = {
                    "mse_mean": float(np.mean(mses)),
                    "mse_std": float(np.std(mses)),
                    "mae_mean": float(np.mean(maes)),
                    "mae_std": float(np.std(maes)),
                    "n_seeds": len(mses),
                    "mses": mses,
                    "maes": maes,
                }
                # ensemble: 多 seed 预测平均
                if len(pred_stack) > 1 and true_ref is not None:
                    ens_pred = np.mean(np.stack(pred_stack, axis=0), axis=0)
                    ens_mse = float(np.mean((ens_pred - true_ref) ** 2))
                    ens_mae = float(np.mean(np.abs(ens_pred - true_ref)))
                    entry["ensemble_mse"] = ens_mse
                    entry["ensemble_mae"] = ens_mae
                    entry["ensemble_pred_path"] = str(model_dir / "ensemble_pred.npy")
                    np.save(model_dir / "ensemble_pred.npy", ens_pred)
                summary[task][model] = entry
    return summary


def plot_pred_vs_true(results_dir: Path, figures_dir: Path, seed_for_plot: int = 42):
    """每个 task / model 画一张预测 vs 真实曲线 (选指定 seed 或第一个可用)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    for task in ["short", "long"]:
        task_dir = results_dir / task
        if not task_dir.exists():
            continue
        for model_dir in sorted(task_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            seed_dir = model_dir / f"seed{seed_for_plot}"
            if not seed_dir.exists():
                seed_dirs = [d for d in model_dir.iterdir() if d.is_dir()]
                if not seed_dirs:
                    continue
                seed_dir = seed_dirs[0]
            pred_path = seed_dir / "pred.npy"
            true_path = seed_dir / "true.npy"
            if not pred_path.exists() or not true_path.exists():
                continue
            pred = np.load(pred_path)
            true = np.load(true_path)
            # 选测试集中间一个样本绘图
            idx = len(pred) // 2
            t = np.arange(len(pred[idx]))
            plt.figure(figsize=(11, 4))
            plt.plot(t, true[idx], label="Ground Truth", color="#1f77b4", linewidth=1.5)
            plt.plot(t, pred[idx], label="Prediction", color="#d62728", linewidth=1.5, linestyle="--")
            plt.title(f"{model_dir.name} - {TASK_NAMES[task]} (测试样本 #{idx}, seed={seed_dir.name[4:]})")
            plt.xlabel("未来天数")
            plt.ylabel("Global_active_power (kWh / 天)")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            out_path = figures_dir / f"pred_vs_true_{task}_{model_dir.name}.png"
            plt.savefig(out_path, dpi=120)
            plt.close()
            print(f"  saved {out_path}")


def plot_model_comparison(results_dir: Path, figures_dir: Path, summary: dict):
    """三模型在同一任务下的对比柱状图 (MSE 和 MAE, 误差条为标准差)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    for task in ["short", "long"]:
        if task not in summary:
            continue
        models = list(summary[task].keys())
        if not models:
            continue
        mse_means = [summary[task][m]["mse_mean"] for m in models]
        mse_stds = [summary[task][m]["mse_std"] for m in models]
        mae_means = [summary[task][m]["mae_mean"] for m in models]
        mae_stds = [summary[task][m]["mae_std"] for m in models]
        x = np.arange(len(models))
        width = 0.35
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].bar(x, mse_means, width, yerr=mse_stds, capsize=5, color=["#4C72B0", "#55A868", "#C44E52"])
        ax[0].set_xticks(x)
        ax[0].set_xticklabels(models, rotation=15)
        ax[0].set_title(f"MSE 比较 - {TASK_NAMES[task]}")
        ax[0].set_ylabel("MSE (kWh^2)")
        ax[0].grid(alpha=0.3, axis="y")
        for i, (m, s) in enumerate(zip(mse_means, mse_stds)):
            ax[0].text(i, m + s + max(mse_means) * 0.01, f"{m:.0f}", ha="center", fontsize=9)
        ax[1].bar(x, mae_means, width, yerr=mae_stds, capsize=5, color=["#4C72B0", "#55A868", "#C44E52"])
        ax[1].set_xticks(x)
        ax[1].set_xticklabels(models, rotation=15)
        ax[1].set_title(f"MAE 比较 - {TASK_NAMES[task]}")
        ax[1].set_ylabel("MAE (kWh)")
        ax[1].grid(alpha=0.3, axis="y")
        for i, (m, s) in enumerate(zip(mae_means, mae_stds)):
            ax[1].text(i, m + s + max(mae_means) * 0.01, f"{m:.1f}", ha="center", fontsize=9)
        plt.tight_layout()
        out_path = figures_dir / f"model_comparison_{task}.png"
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"  saved {out_path}")


def plot_overlay_curve(results_dir: Path, figures_dir: Path, seed_for_plot: int = 42):
    """三模型预测曲线叠加在同一张 Ground Truth 上 (每个任务一张)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = {"lstm": "#4C72B0", "transformer": "#55A868", "cnn_transformer": "#C44E52"}
    labels = {"lstm": "LSTM", "transformer": "Transformer", "cnn_transformer": "CNN+Transformer"}
    for task in ["short", "long"]:
        task_dir = results_dir / task
        if not task_dir.exists():
            continue
        plt.figure(figsize=(12, 5))
        truth_drawn = False
        for model_dir in sorted(task_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            seed_dir = model_dir / f"seed{seed_for_plot}"
            if not seed_dir.exists():
                seed_dirs = [d for d in model_dir.iterdir() if d.is_dir()]
                if not seed_dirs:
                    continue
                seed_dir = seed_dirs[0]
            pred_path = seed_dir / "pred.npy"
            true_path = seed_dir / "true.npy"
            if not pred_path.exists() or not true_path.exists():
                continue
            pred = np.load(pred_path)
            true = np.load(true_path)
            idx = len(pred) // 2
            if not truth_drawn:
                t = np.arange(len(true[idx]))
                plt.plot(t, true[idx], label="Ground Truth", color="#222222", linewidth=2.0, alpha=0.8)
                truth_drawn = True
            plt.plot(
                np.arange(len(pred[idx])),
                pred[idx],
                label=labels.get(model_dir.name, model_dir.name),
                color=colors.get(model_dir.name, None),
                linewidth=1.4,
                linestyle="--",
                alpha=0.85,
            )
        if not truth_drawn:
            plt.close()
            continue
        plt.title(f"三模型预测对比 - {TASK_NAMES[task]} (测试样本 #{idx})")
        plt.xlabel("未来天数")
        plt.ylabel("Global_active_power (kWh / 天)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out_path = figures_dir / f"overlay_{task}.png"
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"  saved {out_path}")


def plot_scatter_and_residual(results_dir: Path, figures_dir: Path, seed_for_plot: int = 42):
    """散点图 (Pred vs True) + 残差分布直方图, 每个任务一张."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = {"lstm": "#4C72B0", "transformer": "#55A868", "cnn_transformer": "#C44E52"}
    labels = {"lstm": "LSTM", "transformer": "Transformer", "cnn_transformer": "CNN+Transformer"}

    for task in ["short", "long"]:
        task_dir = results_dir / task
        if not task_dir.exists():
            continue

        # 收集各模型在指定 seed 的 pred/true
        per_model = {}
        for model_dir in sorted(task_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            seed_dir = model_dir / f"seed{seed_for_plot}"
            if not seed_dir.exists():
                seed_dirs = [d for d in model_dir.iterdir() if d.is_dir()]
                if not seed_dirs:
                    continue
                seed_dir = seed_dirs[0]
            pred_path = seed_dir / "pred.npy"
            true_path = seed_dir / "true.npy"
            if not pred_path.exists() or not true_path.exists():
                continue
            per_model[model_dir.name] = {
                "pred": np.load(pred_path).flatten(),
                "true": np.load(true_path).flatten(),
            }
        if not per_model:
            continue

        # ---- 散点图 ----
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.plot([0, 5000], [0, 5000], "--", color="#888", linewidth=1, label="y = x (理想)")
        for name, d in per_model.items():
            ax.scatter(
                d["true"], d["pred"], s=8, alpha=0.45,
                color=colors.get(name, None),
                label=labels.get(name, name),
            )
        ax.set_xlabel("Ground Truth (kWh/天)")
        ax.set_ylabel("Prediction (kWh/天)")
        ax.set_title(f"预测 vs 真实 散点图 - {TASK_NAMES[task]}")
        ax.set_xlim(0, max(d["true"].max() for d in per_model.values()) * 1.02)
        ax.set_ylim(0, max(d["pred"].max() for d in per_model.values()) * 1.02)
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        out_path = figures_dir / f"scatter_{task}.png"
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"  saved {out_path}")

        # ---- 残差分布图 ----
        plt.figure(figsize=(7.5, 4.5))
        for name, d in per_model.items():
            resid = d["pred"] - d["true"]
            plt.hist(resid, bins=40, alpha=0.55, color=colors.get(name, None),
                     label=labels.get(name, name), density=True)
        plt.axvline(0, color="#222", linestyle="--", linewidth=1)
        plt.xlabel("残差 (Pred − True, kWh/天)")
        plt.ylabel("密度")
        plt.title(f"预测残差分布 - {TASK_NAMES[task]}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out_path = figures_dir / f"residual_{task}.png"
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"  saved {out_path}")

        # ---- 误差随预测步长的变化 ----
        plt.figure(figsize=(8, 4))
        for name, d in per_model.items():
            t_out = d["pred"].shape[0] // len(d["true"]) if d["pred"].shape[0] != d["true"].shape[0] else None
            # pred 和 true 都是 (N*T_out, ) flatten, 需要还原成 (N, T_out) 计算每个步长的 MAE
            # 推断 n_samples
            # 直接用 reshape 失败时 fallback 到按位置平均
            try:
                # 优先用 ensemble 的形状推断
                ens_path = results_dir / task / name / "ensemble_pred.npy"
                if ens_path.exists():
                    ens = np.load(ens_path)
                    n_samples, t_out_val = ens.shape
                    pred_2d = d["pred"][: n_samples * t_out_val].reshape(n_samples, t_out_val)
                    true_2d = d["true"][: n_samples * t_out_val].reshape(n_samples, t_out_val)
                else:
                    continue
                mae_per_step = np.mean(np.abs(pred_2d - true_2d), axis=0)
                plt.plot(np.arange(1, t_out_val + 1), mae_per_step,
                         color=colors.get(name, None),
                         label=labels.get(name, name), linewidth=1.5)
            except Exception:
                continue
        plt.xlabel("预测步长 (天)")
        plt.ylabel("MAE (kWh/天)")
        plt.title(f"各步长 MAE - {TASK_NAMES[task]}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out_path = figures_dir / f"mae_per_step_{task}.png"
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"  saved {out_path}")


def write_summary_md(summary: dict, out_path: Path):
    """写一个 markdown 表汇总 (含 ensemble 行)."""
    lines = ["# 实验结果汇总\n"]
    for task in ["short", "long"]:
        if task not in summary:
            continue
        lines.append(f"## {TASK_NAMES[task]}\n")
        lines.append("| 模型 | MSE (mean ± std) | MAE (mean ± std) | Ensemble MSE | Ensemble MAE | seeds |")
        lines.append("|---|---|---|---|---|---|")
        for model, s in summary[task].items():
            mse_str = f"{s['mse_mean']:.2f} ± {s['mse_std']:.2f}"
            mae_str = f"{s['mae_mean']:.2f} ± {s['mae_std']:.2f}"
            ens_mse = s.get("ensemble_mse")
            ens_mae = s.get("ensemble_mae")
            ens_mse_str = f"{ens_mse:.2f}" if ens_mse is not None else "-"
            ens_mae_str = f"{ens_mae:.2f}" if ens_mae is not None else "-"
            lines.append(f"| {model} | {mse_str} | {mae_str} | {ens_mse_str} | {ens_mae_str} | {s['n_seeds']} |")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--figures_dir", default="figures")
    parser.add_argument("--seed_for_plot", type=int, default=42)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    print("收集指标...")
    summary = collect_metrics(results_dir)
    for task, d in summary.items():
        print(f"\n[{task}]")
        for model, s in d.items():
            ens_mse = s.get("ensemble_mse", float("nan"))
            ens_mae = s.get("ensemble_mae", float("nan"))
            print(
                f"  {model:20s} MSE={s['mse_mean']:.2f}±{s['mse_std']:.2f}  "
                f"MAE={s['mae_mean']:.2f}±{s['mae_std']:.2f}  "
                f"ENS: MSE={ens_mse:.2f} MAE={ens_mae:.2f}"
            )

    save_json(summary, results_dir / "summary.json")
    write_summary_md(summary, results_dir / "summary.md")

    print("\n绘制预测 vs Ground Truth...")
    plot_pred_vs_true(results_dir, figures_dir, args.seed_for_plot)
    print("\n绘制模型对比...")
    plot_model_comparison(results_dir, figures_dir, summary)
    print("\n绘制叠加曲线...")
    plot_overlay_curve(results_dir, figures_dir, args.seed_for_plot)
    print("\n绘制散点图与残差分布...")
    plot_scatter_and_residual(results_dir, figures_dir, args.seed_for_plot)
    print("\n完成.")


if __name__ == "__main__":
    main()
