#!/usr/bin/env python
"""Download and prepare the TA-provided CALVIN LeRobot splits for HW3 task 2.

The Hugging Face dataset is stored as four v2.1 LeRobot split directories:
splitA, splitB, splitC, and splitD. Current LeRobot releases train against v3.0
datasets, so this script downloads the split directories, converts each split
in place with LeRobot's official converter, and optionally merges splitA+B+C
into splitABC for joint training.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


DEFAULT_REPO_ID = "xiaoma26/calvin-lerobot"
DEFAULT_SPLITS = ("splitA", "splitB", "splitC", "splitD")
IMAGENET_IMAGE_STATS = {
    "min": [[[0.0]], [[0.0]], [[0.0]]],
    "max": [[[1.0]], [[1.0]], [[1.0]]],
    "mean": [[[0.485]], [[0.456]], [[0.406]]],
    "std": [[[0.229]], [[0.224]], [[0.225]]],
    "count": [1],
}


def read_info(split_root: Path) -> dict:
    info_path = split_root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing {info_path}. Did download finish?")
    return json.loads(info_path.read_text(encoding="utf-8"))


def visual_feature_keys(info: dict) -> list[str]:
    return [
        key
        for key, feature in info.get("features", {}).items()
        if feature.get("dtype") in {"image", "video"}
    ]


def ensure_visual_stats(split_root: Path) -> None:
    info = read_info(split_root)
    camera_keys = visual_feature_keys(info)
    if not camera_keys:
        return

    stats_path = split_root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    changed = False
    for key in camera_keys:
        feature_stats = stats.setdefault(key, {})
        for stat_name, value in IMAGENET_IMAGE_STATS.items():
            if stat_name not in feature_stats:
                feature_stats[stat_name] = value
                changed = True

    if changed:
        backup_path = stats_path.with_suffix(stats_path.suffix + ".bak_visual")
        if stats_path.exists() and not backup_path.exists():
            shutil.copy2(stats_path, backup_path)
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{split_root.name}: added ImageNet visual stats placeholders for {', '.join(camera_keys)}")


def ensure_episode_stats_counts(split_root: Path) -> None:
    """Patch TA v2.1 metadata so LeRobot's official converter can aggregate stats.

    Some processed v2.1 splits omit the per-feature `count` field in
    `episodes_stats.jsonl`. LeRobot 0.5.x's converter expects it. The count is
    the number of frames in that episode, stored as a one-element list so it
    broadcasts cleanly over vector/image channel statistics.
    """
    episodes_path = split_root / "meta" / "episodes.jsonl"
    stats_path = split_root / "meta" / "episodes_stats.jsonl"
    if not episodes_path.exists() or not stats_path.exists():
        return

    episode_lengths = {}
    for line in episodes_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        episode_lengths[int(item["episode_index"])] = int(item["length"])

    changed = False
    repaired_lines = []
    for line in stats_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        episode_index = int(item["episode_index"])
        count = [episode_lengths[episode_index]]
        for feature_stats in item.get("stats", {}).values():
            if isinstance(feature_stats, dict) and "count" not in feature_stats:
                feature_stats["count"] = count
                changed = True
        repaired_lines.append(json.dumps(item, ensure_ascii=False))

    if changed:
        backup_path = stats_path.with_suffix(stats_path.suffix + ".bak")
        if not backup_path.exists():
            shutil.copy2(stats_path, backup_path)
        stats_path.write_text("\n".join(repaired_lines) + "\n", encoding="utf-8")
        print(f"{split_root.name}: added missing count fields to {stats_path.name}")


def download_splits(repo_id: str, data_root: Path, splits: list[str], revision: str | None) -> None:
    data_root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    allow_patterns: list[str] = []
    for split in splits:
        print(f"Listing files under {split}")
        for item in api.list_repo_tree(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            path_in_repo=split,
            recursive=True,
        ):
            if getattr(item, "type", None) == "file":
                allow_patterns.append(item.path)
    if not allow_patterns:
        raise RuntimeError(
            f"No files were found for splits {splits} in {repo_id}. "
            "Check network access or the dataset repository layout."
        )
    print(f"Downloading {repo_id} splits {', '.join(splits)} into {data_root}")
    print(f"Matched {len(allow_patterns)} files")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=data_root,
        allow_patterns=allow_patterns,
    )


def convert_split_to_v30(split_root: Path, remove_old_v21: bool) -> None:
    info = read_info(split_root)
    version = info.get("codebase_version")
    if version == "v3.0":
        ensure_visual_stats(split_root)
        script_dir = Path(__file__).resolve().parent
        if str(script_dir) not in sys.path:
            sys.path.insert(0, str(script_dir))
        from standardize_lerobot_v30_keys import standardize_split

        standardize_split(split_root)
        print(f"{split_root.name}: already v3.0, skipping conversion")
        return
    if version != "v2.1":
        raise ValueError(f"{split_root} has codebase_version={version!r}; expected v2.1 or v3.0")

    ensure_episode_stats_counts(split_root)

    try:
        from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset
    except Exception as exc:  # pragma: no cover - depends on server env
        raise RuntimeError(
            "Could not import LeRobot's v2.1 -> v3.0 converter. "
            "Install the environment first: pip install -r requirements.txt"
        ) from exc

    print(f"{split_root.name}: converting v2.1 -> v3.0 in place")
    convert_dataset(
        repo_id=f"local/{split_root.name}",
        root=split_root,
        push_to_hub=False,
        force_conversion=True,
    )

    new_info = read_info(split_root)
    if new_info.get("codebase_version") != "v3.0":
        raise RuntimeError(f"{split_root} conversion did not produce codebase_version v3.0")
    ensure_visual_stats(split_root)
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    from standardize_lerobot_v30_keys import standardize_split

    standardize_split(split_root)

    old_root = split_root.with_name(f"{split_root.name}_old")
    if remove_old_v21 and old_root.exists():
        if old_root.parent.resolve() != split_root.parent.resolve() or not old_root.name.endswith("_old"):
            raise RuntimeError(f"Refusing to remove unexpected path: {old_root}")
        print(f"{split_root.name}: removing old v2.1 backup {old_root}")
        shutil.rmtree(old_root)


def convert_splits(data_root: Path, splits: list[str], remove_old_v21: bool) -> None:
    for split in splits:
        convert_split_to_v30(data_root / split, remove_old_v21=remove_old_v21)


def merge_abc(data_root: Path, force: bool) -> None:
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    from merge_v30_splits import merge_splits
    from standardize_lerobot_v30_keys import standardize_split

    merge_splits(
        input_roots=[data_root / "splitA", data_root / "splitB", data_root / "splitC"],
        output_root=data_root / "splitABC",
        scene_name="ABC",
        force=force,
    )
    standardize_split(data_root / "splitABC")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data/calvin_lerobot"))
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--force-merge", action="store_true", help="Overwrite an existing splitABC directory.")
    parser.add_argument(
        "--remove-old-v21",
        action="store_true",
        help="Remove split*_old backups left by the official converter after a successful conversion.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_download:
        download_splits(args.repo_id, args.data_root, args.splits, args.revision)
    if not args.skip_convert:
        convert_splits(args.data_root, args.splits, remove_old_v21=args.remove_old_v21)
    if not args.skip_merge:
        required = {"splitA", "splitB", "splitC"}
        if not required.issubset(set(args.splits)):
            print("Skipping merge because splitA/splitB/splitC were not all requested.")
        else:
            merge_abc(args.data_root, force=args.force_merge)


if __name__ == "__main__":
    main()
