#!/usr/bin/env python3
"""Merge LeRobot v2.1 datasets (official release + converted synthetic data).

The training environments (ACT/DP: LeRobot 0.3.3, OpenPI: its own loader) read
the legacy v2.1 layout, while ``lerobot-edit-dataset`` (LeRobot 0.4.x) only
merges v3.0.  This tool merges v2.1 datasets directly:

* schema = the first dataset's features; other datasets are mapped through the
  RoboSynChallenge legacy aliases (observation.state <-> observation.qpos,
  observation.images.cam_x <-> cam_x.color); features missing from any input
  are dropped (reported) unless ``--strict``;
* per-episode parquet files are re-indexed (episode_index, index, task_index),
  videos are hard-linked (or copied) into the new chunk layout;
* meta/episodes.jsonl, episodes_stats.jsonl, tasks.jsonl, stats.json and
  info.json are regenerated (global stats aggregate the per-episode stats).

Usage::

    python scripts/merge_v21_datasets.py <out_dir> <dataset1> <dataset2> [...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

V21 = "v2.1"
ALIASES = {
    "observation.state": "observation.qpos",
    "observation.images.cam_high": "cam_high.color",
    "observation.images.cam_right_wrist": "cam_right_wrist.color",
    "observation.images.cam_left_wrist": "cam_left_wrist.color",
}
INDEX_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def load_dataset(root: Path) -> dict:
    info = json.loads((root / "meta" / "info.json").read_text())
    if info.get("codebase_version") != V21:
        raise SystemExit(f"{root}: codebase_version {info.get('codebase_version')} != {V21} (convert first)")
    tasks = {row["task_index"]: row["task"] for row in load_jsonl(root / "meta" / "tasks.jsonl")}
    episodes = load_jsonl(root / "meta" / "episodes.jsonl")
    stats_path = root / "meta" / "episodes_stats.jsonl"
    ep_stats = {row["episode_index"]: row["stats"] for row in load_jsonl(stats_path)} if stats_path.is_file() else {}
    return {"root": root, "info": info, "tasks": tasks, "episodes": episodes, "ep_stats": ep_stats}


def alias_map(target_features: dict, source_features: dict) -> dict[str, str]:
    """Return {target_key: source_key} for every target feature available in the source."""
    mapping = {}
    reverse = {v: k for k, v in ALIASES.items()}
    for key in target_features:
        if key in source_features:
            mapping[key] = key
        elif key in ALIASES and ALIASES[key] in source_features:
            mapping[key] = ALIASES[key]
        elif key in reverse and reverse[key] in source_features:
            mapping[key] = reverse[key]
    return mapping


def combine_stats(parts: list[tuple[dict, int]]) -> dict:
    """Aggregate per-episode stats ({key: {min,max,mean,std,count}}) weighted by count."""
    keys = set()
    for stats, _ in parts:
        keys.update(stats.keys())
    out = {}
    for key in sorted(keys):
        entries = [(s[key], n) for s, n in parts if key in s]
        if not entries:
            continue
        counts = np.array([float(np.asarray(e.get("count", n)).reshape(-1)[0]) for e, n in entries])
        means = np.stack([np.asarray(e["mean"], dtype=np.float64) for e, _ in entries])
        stds = np.stack([np.asarray(e["std"], dtype=np.float64) for e, _ in entries])
        total = counts.sum()
        w = (counts / total).reshape((-1,) + (1,) * (means.ndim - 1))
        mean = (w * means).sum(axis=0)
        var = (w * (stds ** 2 + (means - mean) ** 2)).sum(axis=0)
        out[key] = {
            "min": np.min(np.stack([np.asarray(e["min"], dtype=np.float64) for e, _ in entries]), axis=0).tolist(),
            "max": np.max(np.stack([np.asarray(e["max"], dtype=np.float64) for e, _ in entries]), axis=0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(var).tolist(),
            "count": [int(total)],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--strict", action="store_true", help="fail instead of dropping features missing from an input")
    parser.add_argument("--copy-videos", action="store_true", help="copy videos instead of hard-linking")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    datasets = [load_dataset(p.resolve()) for p in args.inputs]
    base = datasets[0]
    fps = base["info"]["fps"]
    chunk_size = int(base["info"].get("chunks_size", 1000))
    target_features = dict(base["info"]["features"])
    dropped = {}
    for ds in datasets[1:]:
        if ds["info"]["fps"] != fps:
            raise SystemExit(f"{ds['root']}: fps {ds['info']['fps']} != {fps}")
        mapping = alias_map(target_features, ds["info"]["features"])
        missing = [k for k in target_features if k not in mapping]
        if missing:
            if args.strict:
                raise SystemExit(f"{ds['root']} lacks features {missing}")
            for k in missing:
                dropped[k] = str(ds["root"])
                target_features.pop(k)
    video_keys = [k for k, f in target_features.items() if f.get("dtype") == "video"]
    data_keys = [k for k in target_features if k not in video_keys]

    (out / "meta").mkdir(parents=True)
    tasks_out: dict[str, int] = {}
    episodes_out, stats_out, stats_parts = [], [], []
    new_ep = 0
    total_frames = 0
    provenance = []
    for ds in datasets:
        mapping = alias_map(target_features, ds["info"]["features"])
        src_task_map = {}
        for ti, text in ds["tasks"].items():
            src_task_map[ti] = tasks_out.setdefault(text, len(tasks_out))
        for ep in sorted(ds["episodes"], key=lambda e: e["episode_index"]):
            old = ep["episode_index"]
            src_chunk = old // int(ds["info"].get("chunks_size", 1000))
            src_parquet = ds["root"] / ds["info"]["data_path"].format(episode_chunk=src_chunk, episode_index=old)
            table = pq.read_table(src_parquet)
            columns = {}
            for key in data_keys:
                src_key = mapping.get(key, key)
                if key in INDEX_KEYS:
                    continue
                columns[key] = table.column(src_key)
            n = table.num_rows
            timestamp = table.column("timestamp") if "timestamp" in table.column_names else pa.array(np.arange(n) / fps)
            frame_index = table.column("frame_index") if "frame_index" in table.column_names else pa.array(np.arange(n))
            old_task_index = table.column("task_index").to_pylist() if "task_index" in table.column_names else [0] * n
            new_task_index = [src_task_map.get(t, 0) for t in old_task_index]
            columns["timestamp"] = timestamp
            columns["frame_index"] = frame_index
            columns["episode_index"] = pa.array([new_ep] * n, type=pa.int64())
            columns["index"] = pa.array(np.arange(total_frames, total_frames + n), type=pa.int64())
            columns["task_index"] = pa.array(new_task_index, type=pa.int64())
            ordered = [k for k in target_features if k in columns] + [k for k in columns if k not in target_features]
            new_table = pa.table({k: columns[k] for k in ordered})
            dst_chunk = new_ep // chunk_size
            dst_parquet = out / f"data/chunk-{dst_chunk:03d}/episode_{new_ep:06d}.parquet"
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(new_table, dst_parquet)
            for vkey in video_keys:
                src_vkey = mapping.get(vkey, vkey)
                src_video = ds["root"] / ds["info"]["video_path"].format(episode_chunk=src_chunk, video_key=src_vkey, episode_index=old)
                dst_video = out / f"videos/chunk-{dst_chunk:03d}/{vkey}/episode_{new_ep:06d}.mp4"
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                if not src_video.is_file():
                    raise SystemExit(f"missing video {src_video}")
                if args.copy_videos:
                    shutil.copy2(src_video, dst_video)
                else:
                    try:
                        os.link(src_video, dst_video)
                    except OSError:
                        shutil.copy2(src_video, dst_video)
            episodes_out.append({"episode_index": new_ep, "tasks": [ds["tasks"].get(t, "") for t in sorted(set(old_task_index))] or ep.get("tasks", []), "length": n})
            if old in ds["ep_stats"]:
                st = {}
                for key in target_features:
                    src_key = mapping.get(key, key)
                    if src_key in ds["ep_stats"][old]:
                        st[key] = ds["ep_stats"][old][src_key]
                for key in INDEX_KEYS:
                    if key in ds["ep_stats"][old] and key not in st:
                        st[key] = ds["ep_stats"][old][key]
                stats_out.append({"episode_index": new_ep, "stats": st})
                stats_parts.append((st, n))
            provenance.append({"episode_index": new_ep, "source": str(ds["root"]), "source_episode_index": old, "frames": n})
            new_ep += 1
            total_frames += n
    info = dict(base["info"])
    info.update({
        "codebase_version": V21,
        "total_episodes": new_ep,
        "total_frames": total_frames,
        "total_tasks": len(tasks_out),
        "total_videos": new_ep * len(video_keys),
        "total_chunks": (new_ep + chunk_size - 1) // chunk_size,
        "chunks_size": chunk_size,
        "splits": {"train": f"0:{new_ep}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": target_features,
    })
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=4) + "\n")
    write_jsonl(out / "meta" / "tasks.jsonl", [{"task_index": i, "task": t} for t, i in sorted(tasks_out.items(), key=lambda kv: kv[1])])
    write_jsonl(out / "meta" / "episodes.jsonl", episodes_out)
    if stats_out:
        write_jsonl(out / "meta" / "episodes_stats.jsonl", stats_out)
        (out / "meta" / "stats.json").write_text(json.dumps(combine_stats(stats_parts), indent=2) + "\n")
    (out / "robosyn_merge.json").write_text(json.dumps({
        "schema_version": "robosyn.merge_v21.v1",
        "inputs": [str(ds["root"]) for ds in datasets],
        "input_episode_counts": [len(ds["episodes"]) for ds in datasets],
        "total_episodes": new_ep, "total_frames": total_frames,
        "dropped_features": dropped, "features": list(target_features),
        "merged_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance_sha256": hashlib.sha256(json.dumps(provenance).encode()).hexdigest(),
    }, indent=2) + "\n")
    write_jsonl(out / "robosyn_merge_provenance.jsonl", provenance)
    print(f"merged {len(datasets)} datasets -> {out}: episodes={new_ep} frames={total_frames} features={list(target_features)}")
    if dropped:
        print(f"dropped features (missing in some input): {dropped}")


if __name__ == "__main__":
    main()
