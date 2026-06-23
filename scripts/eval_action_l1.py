#!/usr/bin/env python
"""Evaluate trained ACT checkpoints on splitD with offline action L1 error."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.utils.constants import ACTION, OBS_IMAGES
except Exception as exc:  # pragma: no cover - depends on experiment env
    raise RuntimeError(
        "LeRobot imports failed. Activate the environment created from environment.yml first."
    ) from exc


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_model_overrides(items: list[str] | None) -> dict[str, str]:
    models: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--model expects name=path, got {item!r}")
        name, path = item.split("=", 1)
        models[name] = path
    return models


def make_dataset(repo_id: str, root: str, revision: str | None, policy_cfg: PreTrainedConfig) -> LeRobotDataset:
    meta = LeRobotDatasetMetadata(repo_id, root=root, revision=revision)
    delta_timestamps = resolve_delta_timestamps(policy_cfg, meta)
    return LeRobotDataset(
        repo_id,
        root=root,
        revision=revision,
        delta_timestamps=delta_timestamps,
    )


def image_uint8_to_float(batch: dict[str, Any], camera_keys: list[str]) -> dict[str, Any]:
    batch = dict(batch)
    for key in camera_keys:
        value = batch.get(key)
        if torch.is_tensor(value) and value.dtype == torch.uint8:
            batch[key] = value.float().div(255.0)
    return batch


def weighted_update(acc: dict[str, float], key: str, value: float, weight: int) -> None:
    acc[f"{key}_sum"] = acc.get(f"{key}_sum", 0.0) + value * weight
    acc[f"{key}_weight"] = acc.get(f"{key}_weight", 0.0) + weight


def finalize_metric(acc: dict[str, float], key: str) -> float | None:
    weight = acc.get(f"{key}_weight", 0.0)
    if weight <= 0:
        return None
    return acc[f"{key}_sum"] / weight


def evaluate_one_model(
    name: str,
    model_path: Path,
    dataset_repo_id: str,
    dataset_root: Path,
    revision: str | None,
    batch_size: int,
    num_workers: int,
    max_batches: int | None,
    device: str,
) -> tuple[dict, list[dict]]:
    policy_cfg = PreTrainedConfig.from_pretrained(model_path)
    policy_cfg.pretrained_path = model_path
    policy_cfg.device = device

    dataset = make_dataset(dataset_repo_id, str(dataset_root), revision, policy_cfg)
    policy = make_policy(policy_cfg, ds_meta=dataset.meta)
    preprocessor, _ = make_pre_post_processors(
        policy_cfg,
        pretrained_path=str(model_path),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    policy.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
    )

    acc: dict[str, float] = {}
    rows: list[dict] = []
    camera_keys = list(dataset.meta.camera_keys)
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)

    with torch.inference_mode():
        for batch_idx, batch in enumerate(tqdm(loader, total=total_batches, desc=f"eval {name}")):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch = image_uint8_to_float(batch, camera_keys)
            batch = preprocessor(batch)
            if policy.config.image_features:
                batch = dict(batch)
                batch[OBS_IMAGES] = [batch[key] for key in policy.config.image_features]
            actions_hat, _ = policy.model(batch)
            l1_loss = (
                F.l1_loss(batch[ACTION], actions_hat, reduction="none")
                * ~batch["action_is_pad"].unsqueeze(-1)
            ).mean()
            sample_count = int(batch[ACTION].shape[0])

            row = {
                "model": name,
                "batch": batch_idx,
                "samples": sample_count,
                "loss": float(l1_loss.item()),
                "l1_loss": float(l1_loss.item()),
            }
            weighted_update(acc, "loss", float(l1_loss.item()), sample_count)
            weighted_update(acc, "l1_loss", float(l1_loss.item()), sample_count)
            rows.append(row)

    summary = {
        "model": name,
        "model_path": str(model_path),
        "dataset_root": str(dataset_root),
        "num_frames": int(dataset.num_frames),
        "num_episodes": int(dataset.num_episodes),
        "batches": len(rows),
        "samples": int(sum(row["samples"] for row in rows)),
        "loss": finalize_metric(acc, "loss"),
        "l1_loss": finalize_metric(acc, "l1_loss"),
        "kld_loss": finalize_metric(acc, "kld_loss"),
    }
    return summary, rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/eval_d_action_error.yaml"))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--dataset-repo-id", default=None)
    parser.add_argument("--model", action="append", help="Override/add a model as name=path.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    dataset_cfg = cfg["dataset"]
    eval_cfg = cfg["eval"]
    models = {name: str(path) for name, path in cfg["models"].items()}
    models.update(parse_model_overrides(args.model))

    dataset_root = args.dataset_root or Path(dataset_cfg["root"])
    dataset_repo_id = args.dataset_repo_id or dataset_cfg["repo_id"]
    revision = dataset_cfg.get("revision")
    batch_size = args.batch_size or int(eval_cfg.get("batch_size", 16))
    num_workers = args.num_workers if args.num_workers is not None else int(eval_cfg.get("num_workers", 4))
    max_batches = args.max_batches if args.max_batches is not None else eval_cfg.get("max_batches")
    device = args.device or eval_cfg.get("device", "cuda")
    output_json = args.output_json or Path(eval_cfg["output_json"])
    output_csv = args.output_csv or Path(eval_cfg["output_csv"])

    summaries = {}
    all_rows: list[dict] = []
    for name, model_path in models.items():
        summary, rows = evaluate_one_model(
            name=name,
            model_path=Path(model_path),
            dataset_repo_id=dataset_repo_id,
            dataset_root=dataset_root,
            revision=revision,
            batch_size=batch_size,
            num_workers=num_workers,
            max_batches=max_batches,
            device=device,
        )
        summaries[name] = summary
        all_rows.extend(rows)

    output = {
        "metric": "ACT normalized action L1 on held-out CALVIN splitD",
        "dataset": {
            "repo_id": dataset_repo_id,
            "root": str(dataset_root),
            "revision": revision,
        },
        "models": summaries,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(output_csv, all_rows)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
