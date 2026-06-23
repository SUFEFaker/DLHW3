#!/usr/bin/env python
"""Plot training curves and splitD action-error bars for the HW3 report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


LOSS_CANDIDATES = (
    "train/loss",
    "loss",
    "train/l1_loss",
    "l1_loss",
    "eval/l1_loss",
)


def read_history(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["run"] = label
    if "_step" not in df.columns:
        df["_step"] = range(len(df))
    return df


def pick_loss_columns(df: pd.DataFrame) -> list[str]:
    cols = [col for col in LOSS_CANDIDATES if col in df.columns]
    if cols:
        return cols
    return [col for col in df.columns if "loss" in col.lower() and pd.api.types.is_numeric_dtype(df[col])]


def plot_training_curves(histories: list[pd.DataFrame], output_dir: Path) -> None:
    if not histories:
        return
    df = pd.concat(histories, ignore_index=True)
    loss_cols = pick_loss_columns(df)
    for col in loss_cols:
        plt.figure(figsize=(7, 4))
        sns.lineplot(data=df, x="_step", y=col, hue="run", errorbar=None)
        plt.xlabel("train step")
        plt.ylabel(col)
        plt.tight_layout()
        out = output_dir / f"{col.replace('/', '_')}.png"
        plt.savefig(out, dpi=220)
        plt.close()
        print(f"wrote {out}")


def plot_eval_json(path: Path, output_dir: Path) -> None:
    if not path:
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for name, summary in payload.get("models", {}).items():
        rows.append({"model": name, "l1_loss": summary.get("l1_loss"), "loss": summary.get("loss")})
    if not rows:
        return
    df = pd.DataFrame(rows)
    plt.figure(figsize=(5, 4))
    sns.barplot(data=df, x="model", y="l1_loss")
    plt.xlabel("model")
    plt.ylabel("splitD normalized action L1")
    plt.tight_layout()
    out = output_dir / "splitD_action_l1.png"
    plt.savefig(out, dpi=220)
    plt.close()
    print(f"wrote {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-history", type=Path, default=None, help="CSV exported from WandB for A-only.")
    parser.add_argument("--abc-history", type=Path, default=None, help="CSV exported from WandB for ABC joint.")
    parser.add_argument("--eval-json", type=Path, default=Path("outputs/eval/splitD_action_l1.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    histories = []
    if args.a_history:
        histories.append(read_history(args.a_history, "A-only"))
    if args.abc_history:
        histories.append(read_history(args.abc_history, "A+B+C"))
    plot_training_curves(histories, args.output_dir)
    if args.eval_json and args.eval_json.exists():
        plot_eval_json(args.eval_json, args.output_dir)


if __name__ == "__main__":
    main()
