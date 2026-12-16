#!/usr/bin/env python3
"""Quality-filter synthesized LeRobot datasets (EmbodiChain 3.0 or 2.1 layout).

Collection already keeps only expert-successful episodes (``filter_dataset_saving``),
so this stage removes *low-quality successes*: jerky or saturated joint
commands, implausibly short/long episodes, non-finite values, stalled arms and
exact duplicates.  Thresholds default to robust statistics (median + k * MAD)
computed on the dataset itself, and every decision is written to a report so
the filter is auditable.

Usage::

    python scripts/filter_trajectories.py <dataset_dir> [--report out.json]
    python scripts/filter_trajectories.py <dataset_dir> --apply --new-repo-id <name>

``--apply`` calls LeRobot's ``lerobot-edit-dataset`` (delete_episodes) so the
filtered copy keeps a valid LeRobot layout, videos and statistics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit("pyarrow is required (available in the core/policy environments)") from exc


def load_info(dataset: Path) -> dict:
    info_path = dataset / "meta" / "info.json"
    if not info_path.is_file():
        raise SystemExit(f"not a LeRobot dataset (missing meta/info.json): {dataset}")
    return json.loads(info_path.read_text())


def iter_frames(dataset: Path, columns: list[str]):
    """Yield (episode_index, frame_index, {col: np.ndarray}) sorted by episode/frame."""
    files = sorted((dataset / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files below {dataset / 'data'}")
    for file in files:
        table = pq.read_table(file, columns=[c for c in columns if c in pq.read_schema(file).names])
        frame = table.to_pydict()
        n = table.num_rows
        for i in range(n):
            yield {col: frame[col][i] for col in frame}


def collect_episode_arrays(dataset: Path, action_key: str, state_key: str) -> dict[int, dict]:
    episodes: dict[int, dict] = {}
    needed = ["episode_index", "frame_index", "timestamp", action_key, state_key]
    for row in iter_frames(dataset, needed):
        ep = int(row["episode_index"])
        bucket = episodes.setdefault(ep, {"frame_index": [], "timestamp": [], "action": [], "state": []})
        bucket["frame_index"].append(int(row["frame_index"]))
        bucket["timestamp"].append(float(row["timestamp"]))
        bucket["action"].append(np.asarray(row[action_key], dtype=np.float64))
        if state_key in row and row[state_key] is not None:
            bucket["state"].append(np.asarray(row[state_key], dtype=np.float64))
    for ep, bucket in episodes.items():
        order = np.argsort(bucket["frame_index"])
        for key in ("frame_index", "timestamp"):
            bucket[key] = np.asarray(bucket[key])[order]
        bucket["action"] = np.stack(bucket["action"])[order]
        bucket["state"] = np.stack(bucket["state"])[order] if bucket["state"] else None
    return episodes


def robust_threshold(values: np.ndarray, k: float, floor: float = 0.0) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("inf")
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median))) * 1.4826
    return max(floor, median + k * mad)


def episode_metrics(bucket: dict, fps: float, gripper_dims: list[int]) -> dict:
    action = bucket["action"]
    n = action.shape[0]
    dt = 1.0 / fps
    finite = bool(np.isfinite(action).all()) and (bucket["state"] is None or bool(np.isfinite(bucket["state"]).all()))
    arm_dims = [d for d in range(action.shape[1]) if d not in gripper_dims]
    arm = action[:, arm_dims] if arm_dims else action
    vel = np.diff(arm, axis=0) / dt if n > 1 else np.zeros((1, arm.shape[1]))
    acc = np.diff(vel, axis=0) / dt if n > 2 else np.zeros((1, arm.shape[1]))
    jerk = np.diff(acc, axis=0) / dt if n > 3 else np.zeros((1, arm.shape[1]))
    path_length = float(np.abs(np.diff(arm, axis=0)).sum()) if n > 1 else 0.0
    static_fraction = float((np.abs(np.diff(arm, axis=0)).max(axis=1) < 1e-6).mean()) if n > 1 else 1.0
    ts = bucket["timestamp"]
    ts_gaps = np.diff(ts) if n > 1 else np.zeros(1)
    gripper = action[:, gripper_dims] if gripper_dims else None
    metrics = {
        "frames": int(n),
        "duration_s": float(n / fps),
        "finite": finite,
        "max_abs_velocity": float(np.abs(vel).max()),
        "max_abs_acceleration": float(np.abs(acc).max()),
        "jerk_rms": float(np.sqrt((jerk ** 2).mean())),
        "path_length": path_length,
        "static_fraction": static_fraction,
        "timestamp_gap_max": float(ts_gaps.max()) if ts_gaps.size else 0.0,
        "timestamp_monotonic": bool((ts_gaps > 0).all()) if ts_gaps.size else True,
        "gripper_min": float(gripper.min()) if gripper is not None and gripper.size else None,
        "gripper_max": float(gripper.max()) if gripper is not None and gripper.size else None,
        "action_sha256": hashlib.sha256(np.ascontiguousarray(action).tobytes()).hexdigest(),
    }
    if bucket["state"] is not None and bucket["state"].shape == action.shape:
        metrics["state_action_gap_mean"] = float(np.abs(bucket["state"][:, arm_dims] - arm).mean())
    return metrics


def decide(metrics: dict[int, dict], args: argparse.Namespace) -> tuple[dict, dict[int, list[str]]]:
    eps = sorted(metrics)
    frames = np.array([metrics[e]["frames"] for e in eps], dtype=float)
    vel = np.array([metrics[e]["max_abs_velocity"] for e in eps])
    acc = np.array([metrics[e]["max_abs_acceleration"] for e in eps])
    jerk = np.array([metrics[e]["jerk_rms"] for e in eps])
    thresholds = {
        "min_frames": args.min_frames if args.min_frames is not None else max(2, int(np.median(frames) / args.length_ratio)),
        "max_frames": args.max_frames if args.max_frames is not None else int(np.median(frames) * args.length_ratio),
        "max_abs_velocity": args.max_velocity if args.max_velocity is not None else robust_threshold(vel, args.mad_k),
        "max_abs_acceleration": args.max_acceleration if args.max_acceleration is not None else robust_threshold(acc, args.mad_k),
        "jerk_rms": args.max_jerk if args.max_jerk is not None else robust_threshold(jerk, args.mad_k),
        "max_static_fraction": args.max_static_fraction,
        "min_path_length": args.min_path_length,
    }
    reasons: dict[int, list[str]] = {}
    seen_hashes: dict[str, int] = {}
    for e in eps:
        m = metrics[e]
        why = []
        if not m["finite"]:
            why.append("non_finite_values")
        if not m["timestamp_monotonic"]:
            why.append("non_monotonic_timestamps")
        if m["frames"] < thresholds["min_frames"]:
            why.append("too_short")
        if m["frames"] > thresholds["max_frames"]:
            why.append("too_long")
        if m["max_abs_velocity"] > thresholds["max_abs_velocity"]:
            why.append("velocity_outlier")
        if m["max_abs_acceleration"] > thresholds["max_abs_acceleration"]:
            why.append("acceleration_outlier")
        if m["jerk_rms"] > thresholds["jerk_rms"]:
            why.append("jerk_outlier")
        if m["static_fraction"] > thresholds["max_static_fraction"]:
            why.append("mostly_static")
        if m["path_length"] < thresholds["min_path_length"]:
            why.append("no_motion")
        if m["action_sha256"] in seen_hashes:
            why.append(f"duplicate_of_episode_{seen_hashes[m['action_sha256']]}")
        else:
            seen_hashes[m["action_sha256"]] = e
        if why:
            reasons[e] = why
    return thresholds, reasons


def apply_filter(dataset: Path, drop: list[int], new_repo_id: str, python_bin: str) -> Path:
    root = dataset.parent
    repo_id = dataset.name
    config = {
        "repo_id": repo_id,
        "root": str(root),
        "new_repo_id": new_repo_id,
        "push_to_hub": False,
        "operation": {"type": "delete_episodes", "episode_indices": drop},
    }
    config_path = root / f"{new_repo_id}.edit_config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    cmd = [python_bin, "-m", "lerobot.scripts.lerobot_edit_dataset", "--config_path", str(config_path)]
    env = dict(os.environ, HF_LEROBOT_HOME=str(root))
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    return root / new_repo_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--report", type=Path, help="JSON report path (default: <dataset>/robosyn_filter_report.json)")
    parser.add_argument("--action-key", default="action")
    parser.add_argument("--state-key", default=None, help="default: observation.state or observation.qpos")
    parser.add_argument("--gripper-dims", default="6,13", help="comma-separated gripper action dims (excluded from velocity stats)")
    parser.add_argument("--mad-k", type=float, default=4.0, help="robust outlier factor (median + k*MAD)")
    parser.add_argument("--length-ratio", type=float, default=2.5, help="keep frames within [median/r, median*r]")
    parser.add_argument("--min-frames", type=int)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--max-velocity", type=float)
    parser.add_argument("--max-acceleration", type=float)
    parser.add_argument("--max-jerk", type=float)
    parser.add_argument("--max-static-fraction", type=float, default=0.9)
    parser.add_argument("--min-path-length", type=float, default=1e-3)
    parser.add_argument("--apply", action="store_true", help="write a filtered copy with lerobot-edit-dataset")
    parser.add_argument("--new-repo-id", help="name of the filtered copy (default: <dataset>_filtered)")
    parser.add_argument("--python", default=sys.executable, help="python with lerobot installed for --apply")
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    info = load_info(dataset)
    features = info.get("features", {})
    state_key = args.state_key or ("observation.state" if "observation.state" in features else "observation.qpos")
    fps = float(info.get("fps", 25))
    gripper_dims = [int(x) for x in args.gripper_dims.split(",") if x.strip()]
    episodes = collect_episode_arrays(dataset, args.action_key, state_key)
    if not episodes:
        raise SystemExit("dataset contains no frames")
    metrics = {e: episode_metrics(b, fps, gripper_dims) for e, b in episodes.items()}
    thresholds, reasons = decide(metrics, args)
    keep = sorted(e for e in metrics if e not in reasons)
    drop = sorted(reasons)
    report = {
        "schema_version": "robosyn.trajectory_filter.v1",
        "dataset": str(dataset),
        "codebase_version": info.get("codebase_version"),
        "fps": fps,
        "action_key": args.action_key,
        "state_key": state_key,
        "gripper_dims": gripper_dims,
        "total_episodes": len(metrics),
        "declared_total_episodes": info.get("total_episodes"),
        "kept_episodes": keep,
        "dropped_episodes": {str(e): reasons[e] for e in drop},
        "thresholds": thresholds,
        "episode_metrics": {str(e): metrics[e] for e in sorted(metrics)},
    }
    if info.get("total_episodes") not in (None, len(metrics)):
        report["warning"] = "episode count in meta/info.json differs from parquet contents"
    report_path = args.report or (dataset / "robosyn_filter_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"episodes={len(metrics)} keep={len(keep)} drop={len(drop)} report={report_path}")
    for e in drop:
        print(f"  drop episode {e}: {', '.join(reasons[e])}")
    if args.apply:
        new_repo_id = args.new_repo_id or f"{dataset.name}_filtered"
        if not drop:
            target = dataset.parent / new_repo_id
            if target.exists():
                raise SystemExit(f"target exists: {target}")
            shutil.copytree(dataset, target, symlinks=True)
            print(f"nothing to drop; copied dataset to {target}")
        else:
            target = apply_filter(dataset, drop, new_repo_id, args.python)
            print(f"filtered dataset written to {target}")
        shutil.copy2(report_path, target / "robosyn_filter_report.json")


if __name__ == "__main__":
    main()
