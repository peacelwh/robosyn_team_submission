#!/usr/bin/env python3
"""Load and transform one real RoboSyn batch without creating a VLA model."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys

import numpy as np

from make_real_split import validate_payload
from domain_mix import expand_subset_episode_index, install_openpi_mixed_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-root", type=Path, required=True)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--asset-id")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--assets-base-dir", type=Path, required=True)
    parser.add_argument("--framework", choices=("jax", "pytorch"), default="jax")
    parser.add_argument("--episodes-file", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "public_test"), default="train")
    parser.add_argument("--mix-real-repo-id")
    parser.add_argument("--mix-real-dataset-dir", type=Path)
    parser.add_argument("--mix-real-ratio", type=float)
    parser.add_argument("--batches", type=int, default=1)
    return parser.parse_args()


def describe(value):
    if dataclasses.is_dataclass(value):
        return {
            field.name: describe(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): describe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [describe(item) for item in value]
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    return type(value).__name__


def main() -> int:
    args = parse_args()
    policy_root = args.policy_root.expanduser().resolve()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    assets_base = args.assets_base_dir.expanduser().resolve()
    if not (dataset_dir / "meta" / "info.json").is_file():
        raise SystemExit(f"dataset metadata is missing: {dataset_dir / 'meta/info.json'}")
    expected_suffix = Path(*args.repo_id.split("/"))
    if dataset_dir.parts[-len(expected_suffix.parts) :] != expected_suffix.parts:
        raise SystemExit(
            f"dataset path {dataset_dir} does not end with repo ID {args.repo_id}"
        )

    project_root = Path(__file__).resolve().parents[1]
    os.environ["HF_LEROBOT_HOME"] = str(dataset_dir.parents[1])
    os.environ["HF_HOME"] = os.environ.get(
        "ROBOSYN_HF_HOME", str(project_root / "data" / "cache" / "huggingface")
    )
    os.environ["TORCH_HOME"] = os.environ.get(
        "ROBOSYN_TORCH_HOME", str(project_root / "data" / "cache" / "torch")
    )
    os.environ["XDG_CACHE_HOME"] = os.environ.get(
        "ROBOSYN_XDG_CACHE_HOME", str(project_root / "data" / "cache" / "xdg")
    )
    sys.path.insert(0, str(policy_root / "src"))

    import openpi.training.config as config_lib
    import openpi.training.data_loader as data_loader

    episode_indices = None
    if args.episodes_file:
        payload = json.loads(args.episodes_file.read_text())
        validate_payload(payload)
        episode_indices = payload["splits"][args.split]["episode_indices"]
        if args.mix_real_repo_id:
            if args.mix_real_dataset_dir is None or args.mix_real_ratio is None:
                raise ValueError("mixed smoke requires real repo ID, dataset directory, and ratio")
            install_openpi_mixed_dataset(
                data_loader,
                real_repo_id=args.mix_real_repo_id,
                real_root=str(args.mix_real_dataset_dir.resolve()),
                real_episodes=episode_indices,
                real_ratio=args.mix_real_ratio,
            )
        else:
            original_dataset_class = data_loader.lerobot_dataset.LeRobotDataset

            def split_dataset(repo_id, *dataset_args, **dataset_kwargs):
                dataset_kwargs["episodes"] = episode_indices
                dataset = original_dataset_class(repo_id, *dataset_args, **dataset_kwargs)
                expand_subset_episode_index(dataset, episode_indices)
                return dataset

            data_loader.lerobot_dataset.LeRobotDataset = split_dataset

    original = config_lib.get_config(args.config_name)
    asset_id = args.asset_id or args.repo_id
    bound = dataclasses.replace(
        original,
        data=dataclasses.replace(
            original.data,
            repo_id=args.repo_id,
            assets=dataclasses.replace(original.data.assets, asset_id=asset_id),
        ),
        assets_base_dir=str(assets_base),
        batch_size=1,
        num_workers=0,
    )
    if args.batches <= 0:
        raise ValueError("--batches must be positive")
    loader = data_loader.create_data_loader(
        bound,
        shuffle=False,
        num_batches=args.batches,
        framework=args.framework,
    )
    loaded_batches = list(loader)
    observation, actions = loaded_batches[-1]
    arrays = []

    def collect(value):
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            arrays.append(value)
        elif dataclasses.is_dataclass(value):
            for field in dataclasses.fields(value):
                collect(getattr(value, field.name))
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item)

    collect(loaded_batches)
    finite = all(
        bool(np.isfinite(np.asarray(array)).all())
        for array in arrays
        if np.issubdtype(np.dtype(array.dtype), np.floating)
    )
    result = {
        "status": "ok" if finite else "non_finite_batch",
        "config": args.config_name,
        "repo_id": args.repo_id,
        "asset_id": asset_id,
        "episode_split": args.split if episode_indices is not None else None,
        "selected_episodes": len(episode_indices) if episode_indices is not None else None,
        "mix_real_ratio": args.mix_real_ratio,
        "batches_checked": len(loaded_batches),
        "dataset_dir": str(dataset_dir),
        "framework": args.framework,
        "finite_float_tensors": finite,
        "batch": describe((observation, actions)),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
