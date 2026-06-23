#!/usr/bin/env python
"""Merge converted LeRobot v3.0 CALVIN splits into one local training dataset.

This is intentionally conservative and supports the TA dataset layout where visual
observations are stored as images inside parquet files. If a future dataset uses
mp4 video features, the script stops with a clear error instead of silently
producing a broken dataset.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def add_visual_stats_placeholders(stats: dict, info: dict) -> dict:
    stats = copy.deepcopy(stats)
    for key, feature in info.get("features", {}).items():
        if feature.get("dtype") not in {"image", "video"}:
            continue
        feature_stats = stats.setdefault(key, {})
        for stat_name, value in IMAGENET_IMAGE_STATS.items():
            feature_stats.setdefault(stat_name, value)
    return stats


def parse_chunk_index(path: Path) -> int:
    return int(path.name.split("-")[-1])


def parse_file_index(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError(f"Could not parse file index from {path}")
    return int(match.group(1))


def format_data_path(template: str, chunk_index: int, file_index: int) -> Path:
    return Path(template.format(chunk_index=chunk_index, file_index=file_index))


def as_array(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == ():
        arr = arr.reshape(1)
    return arr


def json_ready(value: np.ndarray | float) -> list | float:
    arr = np.asarray(value)
    if arr.shape == () or arr.size == 1:
        return float(arr.reshape(-1)[0])
    return arr.tolist()


def aggregate_stats(episodes: pd.DataFrame) -> dict:
    stats: dict[str, dict[str, Any]] = {}
    stat_cols = [col for col in episodes.columns if col.startswith("stats/")]
    features = sorted({col.split("/")[1] for col in stat_cols if len(col.split("/")) >= 3})

    for feature in features:
        needed = {name: f"stats/{feature}/{name}" for name in ("min", "max", "mean", "std", "count")}
        if not all(col in episodes.columns for col in needed.values()):
            continue

        mins = np.stack([as_array(v) for v in episodes[needed["min"]]])
        maxs = np.stack([as_array(v) for v in episodes[needed["max"]]])
        means = np.stack([as_array(v) for v in episodes[needed["mean"]]])
        stds = np.stack([as_array(v) for v in episodes[needed["std"]]])
        counts = np.stack([as_array(v) for v in episodes[needed["count"]]])

        total_count = counts.sum(axis=0)
        safe_count = np.maximum(total_count, 1.0)
        mean = (means * counts).sum(axis=0) / safe_count
        second_moment = ((stds**2 + means**2) * counts).sum(axis=0) / safe_count
        var = np.maximum(second_moment - mean**2, 0.0)

        stats[feature] = {
            "min": json_ready(mins.min(axis=0)),
            "max": json_ready(maxs.max(axis=0)),
            "mean": json_ready(mean),
            "std": json_ready(np.sqrt(var)),
            "count": json_ready(total_count),
        }

    return stats


def read_episodes(root: Path) -> pd.DataFrame:
    episode_files = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"No v3.0 episode metadata parquet files found under {root}")
    return pd.concat([pd.read_parquet(path) for path in episode_files], ignore_index=True)


def validate_split(root: Path) -> dict:
    info = load_json(root / "meta" / "info.json")
    version = info.get("codebase_version")
    if version != "v3.0":
        raise ValueError(f"{root} has codebase_version={version!r}; run prepare_calvin_data.py first")
    video_features = [key for key, ft in info.get("features", {}).items() if ft.get("dtype") == "video"]
    if video_features:
        raise NotImplementedError(
            f"{root} contains video features {video_features}. This merger handles image-in-parquet splits only."
        )
    return info


def copy_extra_meta_files(first_root: Path, output_root: Path) -> None:
    meta_out = output_root / "meta"
    for src in (first_root / "meta").iterdir():
        if src.name in {"info.json", "stats.json", "tasks.parquet", "episodes"}:
            continue
        dst = meta_out / src.name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def load_task_table(root: Path) -> pd.DataFrame:
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    if "task" not in tasks.columns:
        tasks = tasks.reset_index()
    if "task" not in tasks.columns or "task_index" not in tasks.columns:
        raise ValueError(f"Could not read task/task_index columns from {root / 'meta' / 'tasks.parquet'}")
    return tasks[["task", "task_index"]].copy()


def build_unified_tasks(input_roots: list[Path]) -> tuple[pd.DataFrame, dict[str, dict[int, int]]]:
    task_texts: list[str] = []
    for root in input_roots:
        for task in load_task_table(root)["task"].tolist():
            if task not in task_texts:
                task_texts.append(task)

    unified = pd.DataFrame(
        {"task_index": range(len(task_texts))},
        index=pd.Index(task_texts, name="task"),
    )
    task_to_new = {task: idx for idx, task in enumerate(task_texts)}
    mappings: dict[str, dict[int, int]] = {}
    for root in input_roots:
        table = load_task_table(root)
        mappings[root.name] = {
            int(row.task_index): int(task_to_new[row.task])
            for row in table.itertuples(index=False)
        }
    return unified, mappings


def set_or_add_column(table: pa.Table, name: str, array: pa.Array | pa.ChunkedArray) -> pa.Table:
    if name not in table.column_names:
        return table
    index = table.column_names.index(name)
    return table.set_column(index, name, array)


def reindex_and_copy_data_file(
    src_path: Path,
    dst_path: Path,
    episode_offset: int,
    frame_offset: int,
    task_index_map: dict[int, int],
) -> int:
    table = pq.read_table(src_path)
    num_rows = table.num_rows
    if "episode_index" in table.column_names:
        table = set_or_add_column(table, "episode_index", pc.add(table["episode_index"], episode_offset))
    if "index" in table.column_names:
        table = set_or_add_column(table, "index", pc.add(table["index"], frame_offset))
    if "task_index" in table.column_names:
        mapped = [task_index_map[int(value)] for value in table["task_index"].to_pylist()]
        table = set_or_add_column(table, "task_index", pa.array(mapped, type=table.schema.field("task_index").type))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst_path, compression="snappy")
    return num_rows


def merge_splits(input_roots: list[Path], output_root: Path, scene_name: str = "ABC", force: bool = False) -> None:
    input_roots = [root.resolve() for root in input_roots]
    output_root = output_root.resolve()
    if output_root.exists():
        if not force:
            raise FileExistsError(f"{output_root} already exists. Pass --force to overwrite.")
        if output_root in input_roots or output_root.parent == Path(output_root.anchor):
            raise RuntimeError(f"Refusing to remove unsafe output path: {output_root}")
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True)
    (output_root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)

    infos = [validate_split(root) for root in input_roots]
    first_info = infos[0]
    data_template = first_info["data_path"]
    chunks_size = int(first_info.get("chunks_size", 1000))

    unified_tasks, task_index_maps = build_unified_tasks(input_roots)
    unified_tasks.to_parquet(output_root / "meta" / "tasks.parquet", index=True)
    copy_extra_meta_files(input_roots[0], output_root)

    all_episode_frames: list[pd.DataFrame] = []
    episode_offset = 0
    frame_offset = 0
    next_file_index = 0
    total_copied_frames = 0

    for split_root, info in zip(input_roots, infos, strict=True):
        split_name = split_root.name
        task_index_map = task_index_maps[split_name]
        episodes = read_episodes(split_root)
        data_map: dict[tuple[int, int], tuple[int, int]] = {}

        data_files = sorted((split_root / "data").glob("chunk-*/*.parquet"))
        if not data_files:
            raise FileNotFoundError(f"No data parquet files found under {split_root / 'data'}")

        print(f"Merging {split_name}: {len(episodes)} episodes, {len(data_files)} data files")
        for src_path in data_files:
            old_chunk = parse_chunk_index(src_path.parent)
            old_file = parse_file_index(src_path)
            new_chunk = next_file_index // chunks_size
            new_file = next_file_index % chunks_size
            dst_path = output_root / format_data_path(data_template, new_chunk, new_file)
            total_copied_frames += reindex_and_copy_data_file(
                src_path,
                dst_path,
                episode_offset=episode_offset,
                frame_offset=frame_offset,
                task_index_map=task_index_map,
            )
            data_map[(old_chunk, old_file)] = (new_chunk, new_file)
            next_file_index += 1

        episodes = episodes.copy()
        episodes["episode_index"] = episodes["episode_index"] + episode_offset
        if "dataset_from_index" in episodes:
            episodes["dataset_from_index"] = episodes["dataset_from_index"] + frame_offset
        if "dataset_to_index" in episodes:
            episodes["dataset_to_index"] = episodes["dataset_to_index"] + frame_offset

        new_data_indices = episodes.apply(
            lambda row: data_map[(int(row["data/chunk_index"]), int(row["data/file_index"]))],
            axis=1,
        )
        episodes["data/chunk_index"] = [item[0] for item in new_data_indices]
        episodes["data/file_index"] = [item[1] for item in new_data_indices]
        if "meta/episodes/chunk_index" in episodes:
            episodes["meta/episodes/chunk_index"] = 0
        if "meta/episodes/file_index" in episodes:
            episodes["meta/episodes/file_index"] = 0
        if "task_index" in episodes:
            episodes["task_index"] = episodes["task_index"].map(lambda value: task_index_map[int(value)])

        video_columns = [col for col in episodes.columns if col.startswith("videos/")]
        if video_columns:
            raise NotImplementedError(f"Unexpected video metadata columns in {split_name}: {video_columns}")

        all_episode_frames.append(episodes)
        episode_offset += int(info["total_episodes"])
        frame_offset += int(info["total_frames"])

    merged_episodes = pd.concat(all_episode_frames, ignore_index=True)
    episodes_path = output_root / "meta" / "episodes" / "chunk-000" / "file_000.parquet"
    pq.write_table(pa.Table.from_pandas(merged_episodes, preserve_index=False), episodes_path, compression="snappy")

    merged_info = copy.deepcopy(first_info)
    merged_info["codebase_version"] = "v3.0"
    merged_info["total_episodes"] = int(sum(info["total_episodes"] for info in infos))
    merged_info["total_frames"] = int(sum(info["total_frames"] for info in infos))
    merged_info["total_tasks"] = int(len(unified_tasks))
    merged_info["splits"] = {"train": f"0:{merged_info['total_episodes']}"}
    merged_info["scene"] = scene_name
    merged_info["source_splits"] = [root.name for root in input_roots]
    if "total_chunks" in merged_info:
        merged_info["total_chunks"] = int((next_file_index + chunks_size - 1) // chunks_size)
    write_json(output_root / "meta" / "info.json", merged_info)
    write_json(
        output_root / "meta" / "stats.json",
        add_visual_stats_placeholders(aggregate_stats(merged_episodes), merged_info),
    )

    if total_copied_frames != merged_info["total_frames"]:
        raise RuntimeError(
            f"Copied {total_copied_frames} frames but merged info expects {merged_info['total_frames']}"
        )
    print(
        f"Wrote {output_root}: {merged_info['total_episodes']} episodes, "
        f"{merged_info['total_frames']} frames"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-name", default="ABC")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_splits(args.inputs, args.output, scene_name=args.scene_name, force=args.force)


if __name__ == "__main__":
    main()
