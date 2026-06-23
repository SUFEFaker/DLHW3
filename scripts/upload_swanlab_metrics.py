#!/usr/bin/env python
"""Upload HW3 training curves and splitD MAE results to SwanLab."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


def parse_training_log(path: Path) -> dict[str, list[dict[str, float]]]:
    phase = None
    phase_counts = {"A-only": 0, "A+B+C": 0}
    rows: dict[str, list[dict[str, float]]] = {"A-only": [], "A+B+C": []}

    for line in path.read_text(errors="ignore").splitlines():
        if "===== Train A " in line:
            phase = "A-only"
            continue
        if "===== Train ABC " in line:
            phase = "A+B+C"
            continue
        if phase is None or " loss:" not in line or " step:" not in line:
            continue

        loss_match = re.search(r"loss:([0-9.eE+-]+)", line)
        if not loss_match:
            continue

        progress_match = re.search(r"\|\s*(\d+)/100000", line)
        if progress_match:
            step = int(progress_match.group(1))
        else:
            phase_counts[phase] += 1
            step = phase_counts[phase] * 100

        grad_match = re.search(r"grdn:([0-9.eE+-]+)", line)
        lr_match = re.search(r"lr:([0-9.eE+-]+)", line)
        rows[phase].append(
            {
                "step": step,
                "loss": float(loss_match.group(1)),
                "grad_norm": float(grad_match.group(1)) if grad_match else None,
                "lr": float(lr_match.group(1)) if lr_match else None,
            }
        )

    return rows


def save_eval_bar(eval_json: Path, output_path: Path) -> tuple[float, float, float]:
    payload = json.loads(eval_json.read_text(encoding="utf-8"))
    a_only = float(payload["models"]["a_only"]["l1_loss"])
    abc_joint = float(payload["models"]["abc_joint"]["l1_loss"])
    improvement = (a_only - abc_joint) / a_only * 100.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    bars = ax.bar(["A-only", "A+B+C"], [a_only, abc_joint], color=["#5B7FFF", "#2FB344"])
    ax.set_ylabel("splitD normalized Action MAE")
    ax.set_title("Zero-shot Action Error on splitD")
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_ylim(0, max(a_only, abc_joint) * 1.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return a_only, abc_joint, improvement


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--project", default="dlhw3-calvin-act")
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import swanlab

    config = {
        "policy": "ACT",
        "vision_backbone": "ResNet18",
        "chunk_size": 100,
        "batch_size": 16,
        "steps": 100000,
        "lr": 1e-5,
        "kl_weight": 10.0,
        "eval_dataset": "splitD",
    }

    rows_by_phase = parse_training_log(args.log)
    for phase, rows in rows_by_phase.items():
        if not rows:
            print(f"skip {phase}: no training rows found")
            continue

        swanlab.init(
            project=args.project,
            workspace=args.workspace,
            experiment_name=f"{phase}_train_loss",
            description="HW3 Task 2 ACT training curve imported from LeRobot log.",
            config={**config, "train_env": phase},
        )
        for row in rows:
            metrics = {"train/loss": row["loss"]}
            if row["grad_norm"] is not None:
                metrics["train/grad_norm"] = row["grad_norm"]
            if row["lr"] is not None:
                metrics["train/lr"] = row["lr"]
            swanlab.log(metrics, step=int(row["step"]))
        swanlab.finish()
        print(f"uploaded {phase}: {len(rows)} points")

    bar_path = args.output_dir / "splitD_action_l1_bar.png"
    a_only, abc_joint, improvement = save_eval_bar(args.eval_json, bar_path)

    swanlab.init(
        project=args.project,
        workspace=args.workspace,
        experiment_name="splitD_action_l1_eval",
        description="HW3 Task 2 held-out splitD normalized Action MAE.",
        config=config,
    )
    swanlab.log(
        {
            "eval/a_only_action_l1": a_only,
            "eval/abc_joint_action_l1": abc_joint,
            "eval/relative_improvement_percent": improvement,
        },
        step=0,
    )
    if hasattr(swanlab, "Image"):
        swanlab.log({"splitD_action_l1_bar": swanlab.Image(str(bar_path))}, step=0)
    swanlab.finish()
    print(f"uploaded eval: A-only={a_only:.4f}, A+B+C={abc_joint:.4f}, improvement={improvement:.2f}%")
    print(f"wrote {bar_path}")


if __name__ == "__main__":
    main()
