#!/usr/bin/env python
"""Plot additional splitD action-error analysis figures from saved eval files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_LABELS = {
    "a_only": "A-only",
    "abc_joint": "A+B+C",
}
MODEL_COLORS = {
    "a_only": "#5B7FFF",
    "abc_joint": "#2FB344",
}


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def model_color(name: str) -> str:
    return MODEL_COLORS.get(name, "#777777")


def load_eval_summary(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for name, summary in payload.get("models", {}).items():
        rows.append(
            {
                "model": name,
                "label": model_label(name),
                "l1_loss": float(summary["l1_loss"]),
                "samples": int(summary["samples"]),
                "episodes": int(summary["num_episodes"]),
            }
        )
    return pd.DataFrame(rows)


def load_batch_metrics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    metric = "l1_loss" if "l1_loss" in df.columns else "loss"
    df = df.rename(columns={metric: "mae"}).copy()
    df["label"] = df["model"].map(model_label)
    df["weighted_mae"] = df["mae"] * df["samples"]
    df = df.sort_values(["model", "batch"])
    df["cum_mae"] = df.groupby("model")["weighted_mae"].cumsum() / df.groupby("model")["samples"].cumsum()
    return df


def save_summary_csv(summary: pd.DataFrame, batch_df: pd.DataFrame, thresholds: list[float], out: Path) -> None:
    rows = []
    for model, group in batch_df.groupby("model"):
        row = {"model": model, "label": model_label(model)}
        for threshold in thresholds:
            passed = group.loc[group["mae"] <= threshold, "samples"].sum()
            total = group["samples"].sum()
            row[f"batch_pass_rate@{threshold:g}"] = passed / total
        rows.append(row)
    threshold_df = pd.DataFrame(rows)
    merged = summary.merge(threshold_df, on=["model", "label"], how="left")
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)


def plot_mae_bar(summary: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    colors = [model_color(model) for model in summary["model"]]
    bars = ax.bar(summary["label"], summary["l1_loss"], color=colors, width=0.55)
    ax.set_ylabel("Normalized Action MAE on splitD")
    ax.set_title("Zero-shot Action Error on Unseen Environment D")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, summary["l1_loss"].max() * 1.28)
    ax.bar_label(bars, fmt="%.4f", padding=3)

    if {"a_only", "abc_joint"}.issubset(set(summary["model"])):
        a = float(summary.loc[summary["model"] == "a_only", "l1_loss"].iloc[0])
        abc = float(summary.loc[summary["model"] == "abc_joint", "l1_loss"].iloc[0])
        improvement = (a - abc) / a * 100.0
        ax.text(
            0.5,
            summary["l1_loss"].max() * 1.15,
            f"A+B+C reduces MAE by {improvement:.1f}%",
            ha="center",
            color=MODEL_COLORS["abc_joint"],
            fontsize=11,
        )

    fig.tight_layout()
    path = output_dir / "splitD_mae_bar.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_boxplot(df: pd.DataFrame, output_dir: Path) -> Path:
    models = list(MODEL_LABELS)
    groups = [df.loc[df["model"] == model, "mae"].to_numpy() for model in models]
    labels = [model_label(model) for model in models]

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    box = ax.boxplot(groups, positions=np.arange(1, len(groups) + 1), patch_artist=True, showfliers=False)
    for patch, model in zip(box["boxes"], models):
        patch.set_facecolor(model_color(model))
        patch.set_alpha(0.75)
    ax.set_xticks(np.arange(1, len(groups) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Batch-wise normalized Action MAE")
    ax.set_title("splitD Batch-wise Error Distribution")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "splitD_batch_mae_boxplot.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_cdf(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for model, group in df.groupby("model"):
        values = np.sort(group["mae"].to_numpy())
        y = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, y, label=model_label(model), color=model_color(model), linewidth=2)
    ax.set_xlabel("Batch-wise normalized Action MAE")
    ax.set_ylabel("CDF")
    ax.set_title("splitD Error Cumulative Distribution")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = output_dir / "splitD_batch_mae_cdf.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_cumulative(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for model, group in df.groupby("model"):
        ax.plot(group["batch"], group["cum_mae"], label=model_label(model), color=model_color(model), linewidth=2)
    ax.set_xlabel("Evaluation batch")
    ax.set_ylabel("Cumulative mean Action MAE")
    ax.set_title("splitD Evaluation Stability")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = output_dir / "splitD_cumulative_mae.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_threshold_accuracy(df: pd.DataFrame, thresholds: list[float], output_dir: Path) -> Path:
    rows = []
    for model, group in df.groupby("model"):
        total = group["samples"].sum()
        for threshold in thresholds:
            passed = group.loc[group["mae"] <= threshold, "samples"].sum()
            rows.append({"model": model, "label": model_label(model), "threshold": threshold, "pass_rate": passed / total})
    acc = pd.DataFrame(rows)

    x = np.arange(len(thresholds))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for offset, model in zip([-width / 2, width / 2], MODEL_LABELS):
        group = acc[acc["model"] == model].sort_values("threshold")
        ax.bar(x + offset, group["pass_rate"] * 100.0, width, label=model_label(model), color=model_color(model))

    ax.set_xticks(x)
    ax.set_xticklabels([f"{threshold:g}" for threshold in thresholds])
    ax.set_xlabel("MAE threshold")
    ax.set_ylabel("Batch pass rate (%)")
    ax.set_title("Thresholded Action Accuracy on splitD")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = output_dir / "splitD_threshold_accuracy.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def upload_to_swanlab(paths: list[Path], project: str, experiment_name: str) -> None:
    import swanlab

    swanlab.init(project=project, experiment_name=experiment_name)
    payload = {}
    for path in paths:
        if hasattr(swanlab, "Image"):
            payload[path.stem] = swanlab.Image(str(path))
    if payload:
        swanlab.log(payload, step=0)
    swanlab.finish()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--batch-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.12, 0.15, 0.18, 0.20, 0.25])
    parser.add_argument("--upload-swanlab", action="store_true")
    parser.add_argument("--swanlab-project", default="dlhw3-calvin-act")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = load_eval_summary(args.eval_json)
    batch_df = load_batch_metrics(args.batch_csv)
    save_summary_csv(summary, batch_df, args.thresholds, args.output_dir / "splitD_action_error_summary.csv")

    paths = [
        plot_mae_bar(summary, args.output_dir),
        plot_boxplot(batch_df, args.output_dir),
        plot_cdf(batch_df, args.output_dir),
        plot_cumulative(batch_df, args.output_dir),
        plot_threshold_accuracy(batch_df, args.thresholds, args.output_dir),
    ]
    for path in paths:
        print(f"wrote {path}")

    if args.upload_swanlab:
        upload_to_swanlab(paths, args.swanlab_project, "splitD_extra_action_error_figures")


if __name__ == "__main__":
    main()
