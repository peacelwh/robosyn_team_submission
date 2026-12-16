#!/usr/bin/env python3
"""Validate a downloaded LeRobot dataset against its cached Hub tree."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--revision", help="Expected Hugging Face commit")
    parser.add_argument(
        "--sha256",
        action="store_true",
        help="Also hash every LFS file (size checks are always performed)",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    root = args.dataset_dir.resolve()
    tree_dir = root / ".cache" / "huggingface" / "trees"
    revision = args.revision
    if revision:
        tree_path = tree_dir / f"{revision}.json"
    else:
        trees = sorted(tree_dir.glob("*.json"))
        if len(trees) != 1:
            raise SystemExit(f"expected one cached tree in {tree_dir}, found {len(trees)}")
        tree_path = trees[0]
        revision = tree_path.stem
    if not tree_path.is_file():
        raise SystemExit(f"cached Hub tree not found: {tree_path}")

    tree = json.loads(tree_path.read_text())
    files: dict[str, dict[str, object]] = tree["files"]
    missing: list[str] = []
    wrong_size: list[str] = []
    wrong_hash: list[str] = []
    total_bytes = 0
    for relative, metadata in files.items():
        path = root / relative
        expected_size = int(metadata["size"])
        if not path.is_file():
            missing.append(relative)
            continue
        actual_size = path.stat().st_size
        total_bytes += actual_size
        if actual_size != expected_size:
            wrong_size.append(f"{relative}: {actual_size} != {expected_size}")
            continue
        expected_hash = metadata.get("lfs_sha256")
        if args.sha256 and expected_hash and sha256(path) != expected_hash:
            wrong_hash.append(relative)

    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        missing.append("meta/info.json")
        info: dict[str, object] = {}
    else:
        info = json.loads(info_path.read_text())

    paths = list(files)
    parquet = sorted(name for name in paths if name.startswith("data/") and name.endswith(".parquet"))
    videos = sorted(name for name in paths if name.startswith("videos/") and name.endswith(".mp4"))
    cameras = Counter(Path(name).parent.name for name in videos)
    expected_episodes = info.get("total_episodes")
    semantic_errors: list[str] = []
    if isinstance(expected_episodes, int) and len(parquet) != expected_episodes:
        semantic_errors.append(f"parquet episodes: {len(parquet)} != {expected_episodes}")
    if isinstance(expected_episodes, int):
        for camera, count in cameras.items():
            if count != expected_episodes:
                semantic_errors.append(f"video episodes for {camera}: {count} != {expected_episodes}")

    rows = None
    if not missing and not wrong_size:
        try:
            import pyarrow.parquet as pq

            rows = sum(pq.ParquetFile(root / name).metadata.num_rows for name in parquet)
            expected_frames = info.get("total_frames")
            if isinstance(expected_frames, int) and rows != expected_frames:
                semantic_errors.append(f"parquet rows: {rows} != {expected_frames}")
        except ImportError:
            semantic_errors.append("pyarrow is unavailable; parquet row validation was skipped")

    summary = {
        "dataset_dir": str(root),
        "revision": revision,
        "manifest_files": len(files),
        "bytes": total_bytes,
        "episodes": len(parquet),
        "parquet_rows": rows,
        "video_files": len(videos),
        "cameras": dict(sorted(cameras.items())),
        "missing": len(missing),
        "wrong_size": len(wrong_size),
        "wrong_hash": len(wrong_hash),
        "semantic_errors": semantic_errors,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    problems = missing + wrong_size + wrong_hash + semantic_errors
    if problems:
        print("problems:")
        for problem in problems[:25]:
            print(f"- {problem}")
        if len(problems) > 25:
            print(f"- ... {len(problems) - 25} more")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
