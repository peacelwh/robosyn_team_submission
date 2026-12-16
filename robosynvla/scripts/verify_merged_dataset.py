#!/usr/bin/env python3
"""Verify that a merged LeRobot v2.1 dataset is faithful to its sources.

For a sample of episodes from every source (via robosyn_merge_provenance.jsonl):
  * the merged episode's task text (tasks.jsonl through task_index) equals the
    source episode's task text - a remapping bug here silently pairs
    trajectories with another task's language instruction;
  * action and state columns are bit-identical to the source (after the
    legacy/canonical key aliasing the merger applies);
  * frame counts match, and every camera video is the same file (hard link /
    identical content) as the source video.
Read-only.

    python scripts/verify_merged_dataset.py data/lerobot_dataset/synth/all10_sim --per-source 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ALIASES = {
    "observation.state": "observation.qpos",
    "observation.images.cam_high": "cam_high.color",
    "observation.images.cam_right_wrist": "cam_right_wrist.color",
    "observation.images.cam_left_wrist": "cam_left_wrist.color",
}
REVERSE = {v: k for k, v in ALIASES.items()}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source_key(key: str, source_features: dict) -> str | None:
    if key in source_features:
        return key
    if key in ALIASES and ALIASES[key] in source_features:
        return ALIASES[key]
    if key in REVERSE and REVERSE[key] in source_features:
        return REVERSE[key]
    return None


def file_identity(path: Path) -> tuple:
    st = path.stat()
    return (st.st_dev, st.st_ino)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("merged", type=Path)
    parser.add_argument("--per-source", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    merged = args.merged.resolve()
    info = json.loads((merged / "meta" / "info.json").read_text())
    tasks = {row["task_index"]: row["task"] for row in load_jsonl(merged / "meta" / "tasks.jsonl")}
    provenance = load_jsonl(merged / "robosyn_merge_provenance.jsonl")
    features = info["features"]
    video_keys = [k for k, f in features.items() if f.get("dtype") == "video"]
    rng = random.Random(args.seed)

    by_source: dict[str, list[dict]] = {}
    for row in provenance:
        by_source.setdefault(row["source"], []).append(row)

    problems: list[str] = []
    allowed: dict[str, set[str]] = {}
    report = {"merged": str(merged), "episodes": info["total_episodes"], "tasks": tasks, "sources": {}}
    for source, rows in by_source.items():
        src = Path(source)
        src_info = json.loads((src / "meta" / "info.json").read_text())
        src_tasks = {row["task_index"]: row["task"] for row in load_jsonl(src / "meta" / "tasks.jsonl")}
        src_chunk = int(src_info.get("chunks_size", 1000))
        dst_chunk = int(info.get("chunks_size", 1000))
        sample = rng.sample(rows, min(args.per_source, len(rows)))
        checked = 0
        for row in sample:
            old, new = row["source_episode_index"], row["episode_index"]
            src_pq = src / src_info["data_path"].format(episode_chunk=old // src_chunk, episode_index=old)
            dst_pq = merged / info["data_path"].format(episode_chunk=new // dst_chunk, episode_index=new)
            a, b = pq.read_table(src_pq), pq.read_table(dst_pq)
            where = f"{src.name} ep{old} -> merged ep{new}"
            if a.num_rows != b.num_rows:
                problems.append(f"{where}: frames {a.num_rows} != {b.num_rows}")
                continue
            src_task_ids = set(a.column("task_index").to_pylist())
            dst_task_ids = set(b.column("task_index").to_pylist())
            src_texts = {src_tasks[t] for t in src_task_ids}
            dst_texts = {tasks.get(t, f"<missing task_index {t}>") for t in dst_task_ids}
            if src_texts != dst_texts:
                problems.append(f"{where}: task text {sorted(src_texts)} != merged {sorted(dst_texts)}")
            for key in ("action", "observation.state", "observation.qpos"):
                if key not in features:
                    continue
                sk = source_key(key, src_info["features"])
                if sk is None:
                    continue
                x = np.asarray(a.column(sk).to_pylist(), dtype=np.float64)
                y = np.asarray(b.column(key).to_pylist(), dtype=np.float64)
                if x.shape != y.shape or not np.array_equal(x, y):
                    problems.append(f"{where}: column {key} differs from source {sk}")
            ep_index = set(b.column("episode_index").to_pylist())
            if ep_index != {new}:
                problems.append(f"{where}: episode_index column {sorted(ep_index)} != {new}")
            for vkey in video_keys:
                sk = source_key(vkey, src_info["features"])
                src_vid = src / src_info["video_path"].format(episode_chunk=old // src_chunk, video_key=sk, episode_index=old)
                dst_vid = merged / info["video_path"].format(episode_chunk=new // dst_chunk, video_key=vkey, episode_index=new)
                if not dst_vid.is_file():
                    problems.append(f"{where}: missing merged video {dst_vid.name} ({vkey})")
                elif file_identity(src_vid) != file_identity(dst_vid):
                    if hashlib.sha256(src_vid.read_bytes()).digest() != hashlib.sha256(dst_vid.read_bytes()).digest():
                        problems.append(f"{where}: video {vkey} content differs from source")
            checked += 1
        # several inputs may share a directory name (e.g. collected batches), so key by path when needed
        report_key = src.name if src.name not in report["sources"] else str(src)
        allowed[str(src.resolve())] = set(src_tasks.values())
        report["sources"][report_key] = {
            "episodes": len(rows),
            "task_texts": sorted(src_tasks.values()),
            "checked": checked,
        }
    # every merged episode's task must be one of that source's tasks (cheap full pass on episodes.jsonl)
    episodes_meta = load_jsonl(merged / "meta" / "episodes.jsonl")
    src_of = {row["episode_index"]: row["source"] for row in provenance}
    mismatched = 0
    for ep in episodes_meta:
        source = str(Path(src_of[ep["episode_index"]]).resolve())
        if not set(ep.get("tasks", [])) <= allowed.get(source, set()):
            mismatched += 1
    if mismatched:
        problems.append(f"{mismatched} merged episodes list tasks that their source does not contain")
    report["episodes_meta_task_mismatches"] = mismatched
    report["problems"] = problems
    report["status"] = "ok" if not problems else "error"
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
