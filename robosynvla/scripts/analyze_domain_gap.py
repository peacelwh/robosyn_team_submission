#!/usr/bin/env python3
"""Quantify state/action distribution and timing gaps between sim and real data."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def percentile(values: np.ndarray, probability: float) -> np.ndarray:
    return np.quantile(values, probability, axis=0)


def load_vectors(root: Path) -> tuple[np.ndarray, np.ndarray, dict, str]:
    info = json.loads((root / "meta/info.json").read_text())
    features = info.get("features", {})
    state_key = "observation.qpos" if "observation.qpos" in features else "observation.state"
    states = []
    actions = []
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=[state_key, "action"])
        states.append(np.asarray(table[state_key].to_pylist(), dtype=np.float64))
        actions.append(np.asarray(table["action"].to_pylist(), dtype=np.float64))
    if not states:
        raise ValueError(f"no parquet files found under {root}")
    state = np.concatenate(states)
    action = np.concatenate(actions)
    if state.ndim != 2 or action.ndim != 2 or state.shape[1] != 14 or action.shape[1] != 14:
        raise ValueError(f"expected aligned 14-D data, got state={state.shape}, action={action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f"non-finite values found under {root}")
    return state, action, info, state_key


def episode_summary(root: Path, info: dict) -> dict:
    lengths = []
    with (root / "meta/episodes.jsonl").open() as handle:
        for line in handle:
            if line.strip():
                lengths.append(int(json.loads(line)["length"]))
    values = np.asarray(lengths, dtype=np.float64)
    fps = float(info["fps"])
    return {
        "fps": fps,
        "episodes": len(lengths),
        "frames": int(values.sum()),
        "total_duration_seconds": float(values.sum() / fps),
        "episode_frames_mean": float(values.mean()),
        "episode_frames_median": float(np.median(values)),
        "episode_frames_p05": float(np.quantile(values, 0.05)),
        "episode_frames_p95": float(np.quantile(values, 0.95)),
        "episode_seconds_mean": float(values.mean() / fps),
        "episode_seconds_p95": float(np.quantile(values, 0.95) / fps),
    }


def vector_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "mean": values.mean(axis=0),
        "std": values.std(axis=0),
        "q01": percentile(values, 0.01),
        "q50": percentile(values, 0.50),
        "q99": percentile(values, 0.99),
    }


def normalized_wasserstein(
    sim: np.ndarray, real: np.ndarray, pooled_std: np.ndarray
) -> np.ndarray:
    """Return a symmetric, dimensionless quantile-Wasserstein diagnostic.

    Scaling by only the simulation standard deviation explodes when simulation is
    nearly static but real data moves.  The pooled scale is symmetric and keeps
    that important gap visible without producing an arbitrary epsilon ratio.
    """
    grid = np.linspace(0.0, 1.0, 1001)
    sim_quantiles = np.quantile(sim, grid, axis=0)
    real_quantiles = np.quantile(real, grid, axis=0)
    distance = np.mean(np.abs(sim_quantiles - real_quantiles), axis=0)
    return np.divide(
        distance,
        pooled_std,
        out=np.zeros_like(distance),
        where=pooled_std > 1e-8,
    )


def compare(kind: str, sim: np.ndarray, real: np.ndarray) -> tuple[list[dict], dict]:
    sim_stats = vector_stats(sim)
    real_stats = vector_stats(real)
    pooled_std = np.sqrt((sim_stats["std"] ** 2 + real_stats["std"] ** 2) / 2)
    standardized_mean_difference = np.divide(
        real_stats["mean"] - sim_stats["mean"],
        pooled_std,
        out=np.zeros_like(pooled_std),
        where=pooled_std > 1e-8,
    )
    sim_range = sim_stats["q99"] - sim_stats["q01"]
    real_range = real_stats["q99"] - real_stats["q01"]
    range_ratio = np.divide(
        real_range,
        sim_range,
        out=np.full_like(sim_range, np.nan),
        where=sim_range > 1e-8,
    )
    wasserstein = normalized_wasserstein(sim, real, pooled_std)
    rows = []
    for axis in range(sim.shape[1]):
        rows.append(
            {
                "kind": kind,
                "axis": axis,
                "sim_mean": float(sim_stats["mean"][axis]),
                "real_mean": float(real_stats["mean"][axis]),
                "sim_std": float(sim_stats["std"][axis]),
                "real_std": float(real_stats["std"][axis]),
                "sim_q01": float(sim_stats["q01"][axis]),
                "sim_q99": float(sim_stats["q99"][axis]),
                "real_q01": float(real_stats["q01"][axis]),
                "real_q99": float(real_stats["q99"][axis]),
                "standardized_mean_difference": float(standardized_mean_difference[axis]),
                "robust_range_ratio": (
                    float(range_ratio[axis]) if math.isfinite(range_ratio[axis]) else None
                ),
                "normalized_wasserstein": float(wasserstein[axis]),
            }
        )
    absolute_smd = np.abs(standardized_mean_difference)
    summary = {
        "median_abs_standardized_mean_difference": float(np.median(absolute_smd)),
        "max_abs_standardized_mean_difference": float(np.max(absolute_smd)),
        "median_normalized_wasserstein": float(np.median(wasserstein)),
        "max_normalized_wasserstein": float(np.max(wasserstein)),
        "axes_with_abs_smd_gt_1": int((absolute_smd > 1).sum()),
        "near_static_sim_axes": [int(index) for index in np.flatnonzero(sim_stats["std"] <= 1e-6)],
        "near_static_real_axes": [int(index) for index in np.flatnonzero(real_stats["std"] <= 1e-6)],
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--real", required=True, type=Path)
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--sim-revision", required=True)
    parser.add_argument("--real-revision", required=True)
    args = parser.parse_args()
    sim_root = args.sim.resolve()
    real_root = args.real.resolve()
    sim_state, sim_action, sim_info, sim_state_key = load_vectors(sim_root)
    real_state, real_action, real_info, real_state_key = load_vectors(real_root)
    state_rows, state_summary = compare("state", sim_state, real_state)
    action_rows, action_summary = compare("action", sim_action, real_action)
    rows = state_rows + action_rows
    report = {
        "schema_version": "robosyn.domain_gap.v1",
        "interpretation": (
            "descriptive training-data diagnostics only; these values are not evaluation scores"
        ),
        "sim": {
            "path": str(sim_root), "revision": args.sim_revision,
            "state_key": sim_state_key, "rows": len(sim_state),
            **episode_summary(sim_root, sim_info),
        },
        "real": {
            "path": str(real_root), "source_revision": args.real_revision,
            "state_key": real_state_key, "rows": len(real_state),
            **episode_summary(real_root, real_info),
        },
        "state_gap": state_summary,
        "action_gap": action_summary,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"per-axis csv={args.csv}")


if __name__ == "__main__":
    main()
