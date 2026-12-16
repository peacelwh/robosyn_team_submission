#!/usr/bin/env python3
"""Shared deterministic sampling and metadata helpers for sim/real mixing."""
from __future__ import annotations

import os

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np


def validate_ratio(real_ratio: float) -> float:
    value = float(real_ratio)
    if not 0.0 < value < 1.0:
        raise ValueError(f"real ratio must be strictly between 0 and 1, got {value}")
    return value


def epoch_counts(sim_samples: int, real_samples: int, real_ratio: float) -> tuple[int, int]:
    ratio = validate_ratio(real_ratio)
    if sim_samples <= 0 or real_samples <= 0:
        raise ValueError("both source datasets must be non-empty")
    epoch_length = max(
        math.ceil(sim_samples / (1.0 - ratio)),
        math.ceil(real_samples / ratio),
    )
    real_count = round(epoch_length * ratio)
    real_count = min(max(real_count, 1), epoch_length - 1)
    return epoch_length - real_count, real_count


def source_for_position(position: int, real_ratio: float) -> tuple[str, int]:
    """Map an epoch position to source and ordinal using a Bresenham schedule."""
    ratio = validate_ratio(real_ratio)
    if position < 0:
        raise IndexError(position)
    real_before = math.floor(position * ratio)
    real_after = math.floor((position + 1) * ratio)
    if real_after > real_before:
        return "real", real_after - 1
    return "sim", position - real_before


def quantize_timestamps(
    delta_timestamps: dict[str, list[float]], source_fps: float, time_scale: float = 1.0
) -> dict[str, list[float]]:
    """Quantize target-domain offsets to the source FPS grid.

    time_scale > 1 compresses the source domain in time: target offset t is read from the source at t * time_scale,
    so a chunk covers time_scale times more source motion (used to speed up slow real teleoperation demos).

    Negative observation history is kept non-zero when the target requests a
    previous frame but the source has a coarser sampling interval.
    """
    if source_fps <= 0:
        raise ValueError(f"source_fps must be positive, got {source_fps}")
    result: dict[str, list[float]] = {}
    for key, values in delta_timestamps.items():
        quantized = []
        for value in values:
            step = int(round(float(value) * time_scale * source_fps))
            if value < 0 and step == 0:
                step = -1
            quantized.append(step / source_fps)
        result[key] = quantized
    return result


def expand_subset_episode_index(dataset: Any, episode_indices: list[int]) -> None:
    """Repair pinned LeRobot's non-contiguous subset boundary table in place."""
    boundaries = getattr(dataset, "episode_data_index", None)
    if not isinstance(boundaries, dict) or set(boundaries) != {"from", "to"}:
        raise RuntimeError("pinned LeRobot episode_data_index structure changed")
    if len(boundaries["from"]) != len(episode_indices):
        # Newer LeRobot may already expose a table indexed by original ID.
        if len(boundaries["from"]) > max(episode_indices):
            return
        raise RuntimeError("LeRobot subset boundary count does not match selected episodes")
    if episode_indices == list(range(len(episode_indices))):
        return
    size = max(episode_indices) + 1
    expanded = {}
    for name, values in boundaries.items():
        result = values.new_zeros(size)
        for position, episode_index in enumerate(episode_indices):
            result[episode_index] = values[position]
        expanded[name] = result
    dataset.episode_data_index = expanded


def compatible_features(sim_meta: Any, real_meta: Any) -> dict:
    shared = {}
    for key, sim_feature in sim_meta.features.items():
        real_feature = real_meta.features.get(key)
        if real_feature is None:
            continue
        for field in ("dtype", "shape"):
            if sim_feature.get(field) != real_feature.get(field):
                sim_shape = tuple(sim_feature.get("shape") or ())
                real_shape = tuple(real_feature.get("shape") or ())
                channel_permutation = (
                    field == "shape"
                    and sim_feature.get("dtype") in {"video", "image"}
                    and real_feature.get("dtype") == sim_feature.get("dtype")
                    and sorted(sim_shape) == sorted(real_shape)
                    and 3 in sim_shape
                )
                if channel_permutation:
                    continue
                raise ValueError(
                    f"shared feature {key!r} has incompatible {field}: "
                    f"sim={sim_feature.get(field)!r}, real={real_feature.get(field)!r}"
                )
        shared[key] = copy.deepcopy(sim_feature)
    required = {"action"}
    if not required.issubset(shared):
        raise ValueError(f"mixed datasets lack required shared features: {required - set(shared)}")
    return shared


def combine_stats(sim_stats: dict, real_stats: dict, real_ratio: float, keys: set[str]) -> dict:
    """Combine mean/std by mixture moments and bounds by union."""
    ratio = validate_ratio(real_ratio)
    combined = {}
    for key in sorted(keys):
        if key not in sim_stats or key not in real_stats:
            continue
        sim = sim_stats[key]
        real = real_stats[key]
        if not {"mean", "std", "min", "max"}.issubset(sim) or not {
            "mean", "std", "min", "max"
        }.issubset(real):
            continue
        sim_mean = np.asarray(sim["mean"], dtype=np.float64)
        real_mean = np.asarray(real["mean"], dtype=np.float64)
        sim_std = np.asarray(sim["std"], dtype=np.float64)
        real_std = np.asarray(real["std"], dtype=np.float64)
        if sim_mean.shape != real_mean.shape or sim_std.shape != real_std.shape:
            continue
        mixed_mean = (1.0 - ratio) * sim_mean + ratio * real_mean
        second = (1.0 - ratio) * (sim_std**2 + sim_mean**2) + ratio * (
            real_std**2 + real_mean**2
        )
        mixed_std = np.sqrt(np.maximum(second - mixed_mean**2, 0.0))
        template = sim["mean"]
        try:
            import torch

            if isinstance(template, torch.Tensor):
                convert = lambda value, like=template: torch.as_tensor(  # noqa: E731
                    value, dtype=like.dtype
                )
            else:
                convert = np.asarray
        except ImportError:
            convert = np.asarray
        entry = {
            "mean": convert(mixed_mean),
            "std": convert(mixed_std),
            "min": convert(np.minimum(np.asarray(sim["min"]), np.asarray(real["min"]))),
            "max": convert(np.maximum(np.asarray(sim["max"]), np.asarray(real["max"]))),
        }
        if "count" in sim:
            entry["count"] = copy.deepcopy(sim["count"])
        combined[key] = entry
    return combined


class MixedMetadata:
    def __init__(self, sim_meta: Any, real_meta: Any, real_ratio: float):
        self._base_meta = sim_meta
        self._features = compatible_features(sim_meta, real_meta)
        self.stats = combine_stats(
            sim_meta.stats, real_meta.stats, real_ratio, set(self._features)
        )
        for key, feature in self._features.items():
            if feature.get("dtype") in {"video", "image"} and key in sim_meta.stats:
                self.stats[key] = copy.deepcopy(sim_meta.stats[key])
        missing_stats = [
            key
            for key, feature in self._features.items()
            if feature.get("dtype") not in {"string"} and key not in self.stats
        ]
        # Index/timestamp/task fields intentionally have no normalization stats.
        allowed_without_stats = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
        unexpected = [key for key in missing_stats if key not in allowed_without_stats]
        if unexpected:
            raise ValueError(f"shared features lack compatible statistics: {unexpected}")

    def __getattr__(self, name: str):
        try:
            base_meta = object.__getattribute__(self, "_base_meta")
        except AttributeError as error:
            raise AttributeError(name) from error
        return getattr(base_meta, name)

    @property
    def features(self):
        return self._features

    @property
    def image_keys(self):
        return [key for key, ft in self.features.items() if ft["dtype"] == "image"]

    @property
    def video_keys(self):
        return [key for key, ft in self.features.items() if ft["dtype"] == "video"]

    @property
    def camera_keys(self):
        return [key for key, ft in self.features.items() if ft["dtype"] in {"video", "image"}]


class DomainBalancedDataset:
    """Map-style dataset with a deterministic per-epoch domain proportion."""

    def __init__(self, sim_dataset: Any, real_dataset: Any, real_ratio: float):
        self.sim_dataset = sim_dataset
        self.real_dataset = real_dataset
        self.real_ratio = validate_ratio(real_ratio)
        self.sim_count, self.real_count = epoch_counts(
            len(sim_dataset), len(real_dataset), self.real_ratio
        )
        self.meta = MixedMetadata(sim_dataset.meta, real_dataset.meta, self.real_ratio)

    def __len__(self):
        return self.sim_count + self.real_count

    def __getitem__(self, index):
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(index)
        source, ordinal = source_for_position(position, self.real_ratio)
        if source == "real":
            return self.real_dataset[ordinal % len(self.real_dataset)]
        return self.sim_dataset[ordinal % len(self.sim_dataset)]

    def __getattr__(self, name: str):
        try:
            sim_dataset = object.__getattribute__(self, "sim_dataset")
        except AttributeError as error:
            raise AttributeError(name) from error
        return getattr(sim_dataset, name)


def install_openpi_mixed_dataset(
    data_loader_module: Any,
    *,
    real_repo_id: str,
    real_root: str,
    real_episodes: list[int],
    real_ratio: float,
) -> None:
    """Patch the pinned OpenPI loader to construct a balanced two-FPS dataset."""
    ratio = validate_ratio(real_ratio)

    def create_mixed_dataset(data_config, action_horizon: int, model_config):
        repo_id = data_config.repo_id
        if repo_id in (None, "fake"):
            raise ValueError("mixed OpenPI training requires a real simulation repo ID")
        lerobot = data_loader_module.lerobot_dataset
        sim_meta = lerobot.LeRobotDatasetMetadata(repo_id)
        target_delta = {
            key: [step / sim_meta.fps for step in range(action_horizon)]
            for key in data_config.action_sequence_keys
        }
        sim_dataset = lerobot.LeRobotDataset(repo_id, delta_timestamps=target_delta)
        # Optional per-task re-weighting of the simulation part (ROBOSYN_TASK_WEIGHTS).
        from task_weights import maybe_wrap

        sim_dataset = maybe_wrap(sim_dataset, Path(sim_dataset.root))
        real_meta = lerobot.LeRobotDatasetMetadata(real_repo_id, root=real_root)
        time_scale = float(os.environ.get("ROBOSYN_REAL_TIME_SCALE", "1") or 1)
        real_delta = quantize_timestamps(target_delta, float(real_meta.fps), time_scale)
        real_dataset = lerobot.LeRobotDataset(
            real_repo_id,
            root=real_root,
            episodes=real_episodes,
            delta_timestamps=real_delta,
        )
        expand_subset_episode_index(real_dataset, real_episodes)
        dataset = DomainBalancedDataset(sim_dataset, real_dataset, ratio)
        print(
            "ROBOSYN_DOMAIN_MIX="
            f"sim_samples={dataset.sim_count} real_samples={dataset.real_count} "
            f"real_ratio={dataset.real_count / len(dataset):.6f} "
            f"target_fps={sim_meta.fps} real_fps={real_meta.fps} real_time_scale={time_scale}"
        )
        if data_config.prompt_from_task:
            dataset = data_loader_module.TransformedDataset(
                dataset,
                [data_loader_module._transforms.PromptFromLeRobotTask(sim_meta.tasks)],
            )
        return dataset

    data_loader_module.create_torch_dataset = create_mixed_dataset
