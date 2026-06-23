#!/usr/bin/env python
"""Download TA CALVIN LeRobot v2.1 splits without using Hugging Face tree listing.

Some AutoDL/Hugging Face network combinations make `list_repo_tree` return zero
files. The dataset layout is deterministic, so this script downloads exact file
paths with `hf_hub_download` instead of asking the Hub to enumerate the repo.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download
from tqdm import tqdm


DEFAULT_REPO_ID = "xiaoma26/calvin-lerobot"
SPLIT_EPISODES = {
    "splitA": 6089,
    "splitB": 6115,
    "splitC": 5666,
    "splitD": 5124,
}
META_FILES = (
    "meta/info.json",
    "meta/modality.json",
    "meta/episodes.jsonl",
    "meta/episodes_stats.jsonl",
    "meta/stats.json",
    "meta/tasks.jsonl",
)


def expected_paths(split: str, episodes: int) -> list[str]:
    paths = [f"{split}/{name}" for name in META_FILES]
    for episode_index in range(episodes):
        chunk_index = episode_index // 1000
        paths.append(f"{split}/data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet")
    return paths


def download_one(repo_id: str, revision: str | None, local_dir: Path, filename: str) -> str:
    hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        filename=filename,
        local_dir=local_dir,
    )
    return filename


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=list(SPLIT_EPISODES))
    parser.add_argument("--max-workers", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_root.mkdir(parents=True, exist_ok=True)
    filenames: list[str] = []
    for split in args.splits:
        if split not in SPLIT_EPISODES:
            raise ValueError(f"Unknown split {split!r}. Expected one of {sorted(SPLIT_EPISODES)}")
        filenames.extend(expected_paths(split, SPLIT_EPISODES[split]))

    print(f"Downloading {len(filenames)} exact files into {args.data_root}")
    errors: list[tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [
            pool.submit(download_one, args.repo_id, args.revision, args.data_root, filename)
            for filename in filenames
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="download"):
            try:
                future.result()
            except Exception as exc:  # keep going so transient failures are visible together
                errors.append(("", exc))

    if errors:
        print(f"{len(errors)} downloads failed. Re-run the same command to resume, or lower --max-workers.")
        for _, exc in errors[:20]:
            print(f"- {type(exc).__name__}: {exc}")
        raise SystemExit(1)

    print("Download finished.")


if __name__ == "__main__":
    main()
