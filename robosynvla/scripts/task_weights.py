#!/usr/bin/env python3
"""Per-task re-weighting of a merged multi-task LeRobot dataset (opt-in).

A merged dataset (scripts/merge_v21_datasets.py) stores its frames contiguously in
episode order and records, per merged episode, the source dataset and frame count
in ``robosyn_merge_provenance.jsonl``.  ``TaskWeightedDataset`` keeps the epoch
length unchanged and redistributes it over tasks: task *t* receives a share
proportional to ``natural_share_t * weight_t`` (weight 1 everywhere reproduces the
original frame distribution).  Frames are drawn deterministically from a seeded
generator, without replacement while a task's quota fits in its frames.

    ROBOSYN_TASK_WEIGHTS="sample_loading=3,item_assembly=2" (unlisted tasks keep 1)
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

SOURCE_PREFIX = "cobotmagic_Sim_"


def parse_weights(text: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, _, value = item.partition("=")
        if not name or not value:
            raise ValueError(f"bad task weight {item!r}; expected task=weight")
        weight = float(value)
        if not weight > 0:
            raise ValueError(f"task weight must be positive: {item!r}")
        weights[name.strip()] = weight
    return weights


def task_frame_ranges(provenance: Path) -> "OrderedDict[str, list[tuple[int, int]]]":
    """Map task name -> list of [start, stop) global frame ranges."""
    ranges: "OrderedDict[str, list[tuple[int, int]]]" = OrderedDict()
    cursor = 0
    expected_episode = 0
    with provenance.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if int(record["episode_index"]) != expected_episode:
                raise ValueError(f"{provenance}: episodes are not contiguous at {record['episode_index']}")
            name = Path(record["source"]).name
            task = name[len(SOURCE_PREFIX):] if name.startswith(SOURCE_PREFIX) else name
            frames = int(record["frames"])
            ranges.setdefault(task, []).append((cursor, cursor + frames))
            cursor += frames
            expected_episode += 1
    return ranges


def weighted_index_map(ranges, weights: dict[str, float], total: int, seed: int) -> tuple[np.ndarray, dict]:
    unknown = sorted(set(weights) - set(ranges))
    if unknown:
        raise ValueError(f"task weights for tasks not in the dataset: {unknown}")
    frames = {task: np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in spans]) for task, spans in ranges.items()}
    counted = sum(len(v) for v in frames.values())
    if counted != total:
        raise ValueError(f"provenance covers {counted} frames but the dataset has {total}")
    mass = {task: len(frames[task]) * weights.get(task, 1.0) for task in frames}
    norm = sum(mass.values())
    quotas = {task: int(round(total * mass[task] / norm)) for task in frames}
    # Absorb rounding so the epoch length is unchanged.
    largest = max(quotas, key=quotas.get)
    quotas[largest] += total - sum(quotas.values())
    rng = np.random.default_rng(seed)
    parts = []
    for task, pool in frames.items():
        quota = quotas[task]
        if quota <= len(pool):
            parts.append(rng.choice(pool, size=quota, replace=False))
        else:
            extra = rng.choice(pool, size=quota - len(pool), replace=True)
            parts.append(np.concatenate([pool, extra]))
    index_map = np.concatenate(parts)
    report = {task: {"frames": int(len(frames[task])), "natural_share": len(frames[task]) / total,
                     "weight": weights.get(task, 1.0), "share": quotas[task] / total} for task in frames}
    return index_map, report


class TaskWeightedDataset:
    """Map-style view of ``dataset`` whose epoch follows the task weights."""

    def __init__(self, dataset: Any, provenance: Path, weights: dict[str, float], seed: int = 0):
        self.dataset = dataset
        self.index_map, self.report = weighted_index_map(
            task_frame_ranges(provenance), weights, len(dataset), seed
        )

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, index):
        return self.dataset[int(self.index_map[int(index)])]

    def __getattr__(self, name: str):
        try:
            dataset = object.__getattribute__(self, "dataset")
        except AttributeError as error:
            raise AttributeError(name) from error
        return getattr(dataset, name)


def maybe_wrap(dataset: Any, dataset_root: Path) -> Any:
    """Wrap ``dataset`` when ROBOSYN_TASK_WEIGHTS is set; otherwise return it unchanged."""
    text = os.environ.get("ROBOSYN_TASK_WEIGHTS", "").strip()
    if not text:
        return dataset
    provenance = dataset_root / "robosyn_merge_provenance.jsonl"
    if not provenance.is_file():
        raise FileNotFoundError(f"ROBOSYN_TASK_WEIGHTS needs {provenance}")
    wrapped = TaskWeightedDataset(dataset, provenance, parse_weights(text),
                                  seed=int(os.environ.get("ROBOSYN_TASK_WEIGHT_SEED", "0")))
    shares = ", ".join(f"{task}={info['share']:.3f}(x{info['weight']:g})" for task, info in wrapped.report.items())
    print(f"ROBOSYN_TASK_WEIGHTS epoch={len(wrapped)} shares: {shares}")
    return wrapped
