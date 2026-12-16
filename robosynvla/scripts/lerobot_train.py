#!/usr/bin/env python3
"""Run the official ACT/DP trainer with a verified episode split."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys

from make_real_split import validate_payload
from domain_mix import (
    DomainBalancedDataset,
    expand_subset_episode_index,
    quantize_timestamps,
    validate_ratio,
)


def load_official_train(policy_root: Path):
    script = policy_root / "scripts" / "train.py"
    if not script.is_file():
        raise FileNotFoundError(f"official policy trainer is missing: {script}")
    spec = importlib.util.spec_from_file_location("robosyn_official_policy_train", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, script


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy_root", type=Path)
    parser.add_argument("--episodes-file", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("train", "validation", "public_test"), default="train"
    )
    parser.add_argument("--secondary-dataset-root", type=Path)
    parser.add_argument("--secondary-repo-id")
    parser.add_argument("--real-ratio", type=float)
    args, official_args = parser.parse_known_args()
    payload = json.loads(args.episodes_file.read_text())
    validate_payload(payload)
    episode_indices = payload["splits"][args.split]["episode_indices"]
    if not episode_indices:
        raise ValueError(f"split {args.split!r} has no episodes")

    policy_root = args.policy_root.resolve()
    mixed = args.secondary_dataset_root is not None or args.secondary_repo_id is not None
    if mixed:
        if args.secondary_dataset_root is None or not args.secondary_repo_id:
            raise ValueError("mixed training requires both secondary dataset root and repo ID")
        if args.real_ratio is None:
            raise ValueError("mixed training requires --real-ratio")
        validate_ratio(args.real_ratio)
    elif args.real_ratio is not None:
        raise ValueError("--real-ratio requires a secondary dataset")
    module, script = load_official_train(policy_root)
    original_patch = module._patch_lerobot_dataset_factory

    def patch_with_split(distributed_context=None):
        import lerobot.scripts.train as train_module

        raw_make_dataset = train_module.make_dataset

        def make_split_dataset(cfg):
            if not mixed:
                if cfg.dataset.episodes not in (None, episode_indices):
                    raise ValueError("official config already specifies a conflicting episode subset")
                cfg.dataset.episodes = episode_indices
                dataset = raw_make_dataset(cfg)
                # LeRobot computes subset statistics on dataset.stats but leaves
                # dataset.meta.stats at the full-dataset value used by make_policy.
                if not hasattr(dataset, "stats"):
                    raise RuntimeError("pinned LeRobot no longer exposes subset dataset.stats")
                expand_subset_episode_index(dataset, episode_indices)
                dataset.meta.stats = dataset.stats
                return dataset

            if cfg.dataset.episodes is not None:
                raise ValueError("simulation source must not have an episode filter in mixed mode")
            sim_dataset = raw_make_dataset(cfg)
            from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

            real_root = args.secondary_dataset_root.resolve()
            real_meta = LeRobotDatasetMetadata(args.secondary_repo_id, root=real_root)
            target_delta = sim_dataset.delta_timestamps or {}
            real_delta = quantize_timestamps(target_delta, float(real_meta.fps))
            real_dataset = LeRobotDataset(
                args.secondary_repo_id,
                root=real_root,
                episodes=episode_indices,
                delta_timestamps=real_delta,
                image_transforms=sim_dataset.image_transforms,
                video_backend=cfg.dataset.video_backend,
            )
            expand_subset_episode_index(real_dataset, episode_indices)
            if not hasattr(real_dataset, "stats"):
                raise RuntimeError("pinned LeRobot no longer exposes real subset stats")
            real_dataset.meta.stats = real_dataset.stats
            dataset = DomainBalancedDataset(sim_dataset, real_dataset, args.real_ratio)
            # Both official baselines use ImageNet visual normalization. Preserve
            # the primary source's already-overridden camera statistics exactly.
            for key in dataset.meta.camera_keys:
                if key in sim_dataset.meta.stats:
                    dataset.meta.stats[key] = copy.deepcopy(sim_dataset.meta.stats[key])
            print(
                "ROBOSYN_DOMAIN_MIX="
                f"sim_samples={dataset.sim_count} real_samples={dataset.real_count} "
                f"real_ratio={dataset.real_count / len(dataset):.6f} "
                f"target_fps={sim_dataset.meta.fps} real_fps={real_meta.fps}"
            )
            return dataset

        train_module.make_dataset = make_split_dataset
        return original_patch(distributed_context)

    module._patch_lerobot_dataset_factory = patch_with_split
    sys.argv = [str(script), *official_args]
    print(
        f"ROBOSYN_EPISODE_SPLIT={args.split} episodes={len(episode_indices)} "
        f"manifest={args.episodes_file.resolve()}"
    )
    module.main()


if __name__ == "__main__":
    main()
