#!/usr/bin/env python3
"""Compute train-only OpenPI norm stats for a physical-time-aligned sim/real mix."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

from domain_mix import epoch_counts, source_for_position, validate_ratio
from make_real_split import validate_payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fast_module(policy_root: Path):
    path = policy_root / "scripts" / "compute_norm_stat_fast_fix.py"
    spec = importlib.util.spec_from_file_location("robosyn_mixed_fast_norm", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FrameSource:
    def __init__(self, root: Path, selected_episodes: set[int] | None = None):
        self.root = root.resolve()
        self.info = json.loads((self.root / "meta/info.json").read_text())
        records = [
            json.loads(line)
            for line in (self.root / "meta/episodes.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if selected_episodes is not None:
            records = [
                record for record in records if int(record["episode_index"]) in selected_episodes
            ]
            actual = {int(record["episode_index"]) for record in records}
            if actual != selected_episodes:
                raise ValueError(
                    f"selected episodes missing from {self.root}: {sorted(selected_episodes - actual)}"
                )
        self.records = sorted(records, key=lambda record: int(record["episode_index"]))
        if not self.records:
            raise ValueError(f"no episodes selected under {self.root}")
        features = self.info["features"]
        self.state_key = next(
            (key for key in ("observation.qpos", "observation.state") if key in features), None
        )
        self.action_key = next((key for key in ("action", "actions") if key in features), None)
        if self.state_key is None or self.action_key is None:
            raise ValueError(f"state/action columns not found under {self.root}")
        self.fps = float(self.info["fps"])
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        for record in self.records:
            index = int(record["episode_index"])
            chunk = index // int(self.info.get("chunks_size", 1000))
            pattern = self.info.get(
                "data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
            )
            path = self.root / pattern.format(episode_chunk=chunk, episode_index=index)
            frame = pd.read_parquet(path, columns=[self.state_key, self.action_key])
            states = np.asarray(np.stack(frame[self.state_key]), dtype=np.float32)
            actions = np.asarray(np.stack(frame[self.action_key]), dtype=np.float32)
            expected = int(record["length"])
            if len(states) != expected or len(actions) != expected:
                raise ValueError(f"episode length mismatch in {path}")
            self.states.append(states)
            self.actions.append(actions)
        self.lengths = np.asarray([len(values) for values in self.states], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lengths)[:-1]])
        self.frames = int(self.lengths.sum())

    def sample(self, global_index: int, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        episode = int(np.searchsorted(self.starts, global_index, side="right") - 1)
        local = int(global_index - self.starts[episode])
        state = self.states[episode][local]
        indices = np.minimum(local + offsets, len(self.actions[episode]) - 1)
        return state, self.actions[episode][indices]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-root", required=True, type=Path)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--sim-repo-id", required=True)
    parser.add_argument("--sim-dir", required=True, type=Path)
    parser.add_argument("--real-repo-id", required=True)
    parser.add_argument("--real-dir", required=True, type=Path)
    parser.add_argument("--real-split", required=True, type=Path)
    parser.add_argument("--split", default="train", choices=("train",))
    parser.add_argument("--real-ratio", required=True, type=float)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--assets-base-dir", required=True, type=Path)
    parser.add_argument("--seed", default=1000, type=int)
    parser.add_argument("--real-time-scale", default=1.0, type=float, help="ROBOSYN_REAL_TIME_SCALE used for training")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    ratio = validate_ratio(args.real_ratio)
    payload = json.loads(args.real_split.read_text())
    validate_payload(payload)
    real_episodes = set(payload["splits"][args.split]["episode_indices"])

    policy_root = args.policy_root.resolve()
    sys.path.insert(0, str(policy_root / "src"))
    module = load_fast_module(policy_root)
    config = module._config.get_config(args.config_name)
    data_factory = dataclasses.replace(
        config.data,
        repo_id=args.sim_repo_id,
        assets=dataclasses.replace(config.data.assets, asset_id=args.asset_id),
    )
    bound = dataclasses.replace(
        config, data=data_factory, assets_base_dir=str(args.assets_base_dir.resolve())
    )
    data_config = bound.data.create(bound.assets_dirs, bound.model)
    delta_mask = module._get_delta_action_mask(data_config)

    sim = FrameSource(args.sim_dir)
    real = FrameSource(args.real_dir, real_episodes)
    if sim.states[0].shape[1:] != real.states[0].shape[1:]:
        raise ValueError("sim/real state dimensions differ")
    if sim.actions[0].shape[1:] != real.actions[0].shape[1:]:
        raise ValueError("sim/real action dimensions differ")
    horizon = int(bound.model.action_horizon)
    sim_offsets = np.arange(horizon, dtype=np.int64)
    real_offsets = np.rint(np.arange(horizon) * args.real_time_scale * real.fps / sim.fps).astype(np.int64)
    sim_count, real_count = epoch_counts(sim.frames, real.frames, ratio)
    epoch_length = sim_count + real_count
    batch_size = int(bound.batch_size)
    usable = (min(epoch_length, args.max_frames) if args.max_frames else epoch_length)
    usable = (usable // batch_size) * batch_size
    if usable < batch_size:
        raise ValueError("not enough mixed samples for one normalization batch")
    rng = np.random.default_rng(args.seed)
    sim_order = rng.permutation(sim.frames)
    real_order = rng.permutation(real.frames)
    stats = {
        "state": module.normalize.RunningStats(),
        "actions": module.normalize.RunningStats(),
    }

    for start in tqdm(range(0, usable, batch_size), desc="Mixed norm batches"):
        states = []
        actions = []
        for position in range(start, start + batch_size):
            source, ordinal = source_for_position(position, ratio)
            if source == "real":
                index = int(real_order[ordinal % real.frames])
                state, action = real.sample(index, real_offsets)
            else:
                index = int(sim_order[ordinal % sim.frames])
                state, action = sim.sample(index, sim_offsets)
            states.append(state)
            actions.append(action)
        state_batch = np.stack(states)
        action_batch = np.stack(actions)
        action_batch = module._apply_delta_actions(state_batch, action_batch, delta_mask)
        stats["state"].update(state_batch)
        stats["actions"].update(action_batch)

    norm_stats = {key: value.get_statistics() for key, value in stats.items()}
    output_dir = bound.assets_dirs / args.asset_id
    module.normalize.save(output_dir, norm_stats)
    norm_path = Path(output_dir) / "norm_stats.json"
    manifest = {
        "schema_version": "robosyn.openpi_mixed_norm.v1",
        "config_name": args.config_name,
        "sim_repo_id": args.sim_repo_id,
        "real_repo_id": args.real_repo_id,
        "real_split_sha256": sha256_file(args.real_split),
        "real_split_name": args.split,
        "seed": args.seed,
        "requested_real_ratio": ratio,
        "real_time_scale": float(args.real_time_scale),
        "epoch_sim_samples": sim_count,
        "epoch_real_samples": real_count,
        "samples_used_after_drop_last": usable,
        "target_fps": sim.fps,
        "real_fps": real.fps,
        "action_horizon": horizon,
        "real_native_action_steps_in_target_horizon": int(real_offsets.max() + 1),
        "norm_stats_sha256": sha256_file(norm_path),
    }
    manifest_path = Path(output_dir) / "mix_norm_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"ROBOSYN_MIXED_NORM_STATS=OK path={norm_path}")


if __name__ == "__main__":
    main()
