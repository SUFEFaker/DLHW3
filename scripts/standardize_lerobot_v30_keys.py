#!/usr/bin/env python
"""Rename TA CALVIN v3.0 dataset keys to LeRobot policy conventions.

The TA dataset uses short feature names such as `image`, `wrist_image`,
`state`, and `actions`. LeRobot 0.5.x policy processors expect observations to
use the `observation.*` namespace and ACT expects the action feature to be named
`action`. This script rewrites metadata and parquet column names in place.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


FEATURE_RENAMES = {
    "image": "observation.images.image",
    "wrist_image": "observation.images.wrist_image",
    "state": "observation.state",
    "actions": "action",
}

IMAGENET_IMAGE_STATS = {
    "min": [[[0.0]], [[0.0]], [[0.0]]],
    "max": [[[1.0]], [[1.0]], [[1.0]]],
    "mean": [[[0.485]], [[0.456]], [[0.406]]],
    "std": [[[0.229]], [[0.224]], [[0.225]]],
    "count": [1],
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def rename_feature_key(key: str) -> str:
    return FEATURE_RENAMES.get(key, key)


def rename_episode_stats_column(column: str) -> str:
    for old, new in FEATURE_RENAMES.items():
        prefix = f"stats/{old}/"
        if column.startswith(prefix):
            return f"stats/{new}/" + column[len(prefix) :]
    return column


def rewrite_parquet_columns(path: Path, mapper) -> bool:
    table = pq.read_table(path)
    new_columns = [mapper(column) for column in table.column_names]
    if new_columns == table.column_names:
        return False

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    pq.write_table(table.rename_columns(new_columns), tmp_path, compression="snappy")
    tmp_path.replace(path)
    return True


def standardize_info(split_root: Path) -> list[str]:
    info_path = split_root / "meta" / "info.json"
    info = load_json(info_path)
    features = info.get("features", {})
    for old, new in FEATURE_RENAMES.items():
        if old in features:
            features[new] = features.pop(old)

    if "action" in features:
        action_dim = int(features["action"]["shape"][0])
        features["action"]["names"] = [f"action_{idx}" for idx in range(action_dim)]
    if "observation.state" in features:
        state_dim = int(features["observation.state"]["shape"][0])
        features["observation.state"]["names"] = [f"state_{idx}" for idx in range(state_dim)]

    write_json(info_path, info)
    return [
        key
        for key, feature in features.items()
        if feature.get("dtype") in {"image", "video"}
    ]


def standardize_stats(split_root: Path, visual_keys: list[str]) -> None:
    stats_path = split_root / "meta" / "stats.json"
    stats = load_json(stats_path) if stats_path.exists() else {}
    for old, new in FEATURE_RENAMES.items():
        if old in stats:
            stats[new] = stats.pop(old)
    for key in visual_keys:
        feature_stats = stats.setdefault(key, {})
        for stat_name, value in IMAGENET_IMAGE_STATS.items():
            feature_stats.setdefault(stat_name, value)
    write_json(stats_path, stats)


def standardize_split(split_root: Path) -> None:
    split_root = split_root.resolve()
    backup_marker = split_root / "meta" / ".standardized_lerobot_v30_keys"
    visual_keys = standardize_info(split_root)
    standardize_stats(split_root, visual_keys)

    data_changed = 0
    for path in sorted((split_root / "data").glob("chunk-*/*.parquet")):
        data_changed += rewrite_parquet_columns(path, rename_feature_key)

    episode_changed = 0
    for path in sorted((split_root / "meta" / "episodes").glob("chunk-*/*.parquet")):
        episode_changed += rewrite_parquet_columns(path, rename_episode_stats_column)

    if not backup_marker.exists():
        backup_marker.write_text("ok\n", encoding="utf-8")

    print(
        f"{split_root.name}: standardized keys; "
        f"data files changed={data_changed}, episode metadata changed={episode_changed}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["splitA", "splitB", "splitC", "splitD", "splitABC"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for split in args.splits:
        standardize_split(args.data_root / split)


if __name__ == "__main__":
    main()
