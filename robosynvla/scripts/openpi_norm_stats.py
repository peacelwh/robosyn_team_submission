#!/usr/bin/env python3
"""Compute task-bound OpenPI norm stats without editing the official submodule."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import dataclasses
import importlib.util
import json
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

from make_real_split import validate_payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-root", type=Path, required=True)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--assets-base-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--episodes-file", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "public_test"), default="train")
    return parser.parse_args()


def load_fast_norm_script(policy_root: Path):
    script = policy_root / "scripts" / "compute_norm_stat_fast_fix.py"
    if not script.is_file():
        raise FileNotFoundError(f"Official fast norm-stat script not found: {script}")
    spec = importlib.util.spec_from_file_location("robosyn_openpi_fast_norm", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def dataset_view(dataset_dir: Path, episodes_file: Path | None, split: str):
    if episodes_file is None:
        yield dataset_dir
        return
    payload = json.loads(episodes_file.read_text())
    validate_payload(payload)
    selected = set(payload["splits"][split]["episode_indices"])
    if not selected:
        raise ValueError(f"split {split!r} is empty")
    with tempfile.TemporaryDirectory(prefix="robosyn_norm_view_") as directory:
        view = Path(directory)
        shutil.copytree(dataset_dir / "meta", view / "meta")
        os.symlink(dataset_dir / "data", view / "data", target_is_directory=True)

        def filter_jsonl(name: str) -> list[dict]:
            path = view / "meta" / name
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            kept = [record for record in records if int(record["episode_index"]) in selected]
            if {int(record["episode_index"]) for record in kept} != selected:
                raise ValueError(f"{name} does not cover selected episodes")
            path.write_text("".join(json.dumps(record) + "\n" for record in kept))
            return kept

        episodes = filter_jsonl("episodes.jsonl")
        stats_path = view / "meta" / "episodes_stats.jsonl"
        if stats_path.is_file():
            filter_jsonl("episodes_stats.jsonl")
        info_path = view / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        info["total_episodes"] = len(episodes)
        info["total_frames"] = sum(int(record["length"]) for record in episodes)
        camera_count = sum(
            feature.get("dtype") == "video" for feature in info.get("features", {}).values()
        )
        if "total_videos" in info:
            info["total_videos"] = len(episodes) * camera_count
        info_path.write_text(json.dumps(info, indent=4) + "\n")
        print(
            f"ROBOSYN_NORM_SPLIT={split} episodes={len(episodes)} "
            f"manifest={episodes_file.resolve()}"
        )
        yield view


def main() -> None:
    args = parse_args()
    policy_root = args.policy_root.resolve()
    dataset_dir = args.dataset_dir.resolve()
    assets_base_dir = args.assets_base_dir.resolve()
    if not (dataset_dir / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"LeRobot meta/info.json not found under {dataset_dir}")

    module = load_fast_norm_script(policy_root)
    original_get_config = module._config.get_config
    original_config = original_get_config(args.config_name)
    bound_config = dataclasses.replace(
        original_config,
        data=dataclasses.replace(
            original_config.data,
            repo_id=args.repo_id,
            assets=dataclasses.replace(original_config.data.assets, asset_id=args.asset_id),
        ),
        assets_base_dir=str(assets_base_dir),
    )

    def get_bound_config(config_name: str):
        if config_name != args.config_name:
            return original_get_config(config_name)
        return bound_config

    module._config.get_config = get_bound_config
    with dataset_view(dataset_dir, args.episodes_file, args.split) as selected_dataset:
        module.main(
            config_name=args.config_name,
            base_dir=str(selected_dataset),
            max_frames=args.max_frames,
        )

    produced = assets_base_dir / args.config_name / args.repo_id / "norm_stats.json"
    expected = assets_base_dir / args.config_name / args.asset_id / "norm_stats.json"
    if produced != expected and produced.is_file():
        expected.parent.mkdir(parents=True, exist_ok=True)
        os.replace(produced, expected)
        print(f"ROBOSYN_NORM_RELOCATED source={produced} target={expected}")
    if not expected.is_file():
        raise RuntimeError(f"Norm-stat computation returned without writing {expected}")
    if args.episodes_file:
        manifest = {
            "schema_version": "robosyn.openpi_split_norm.v1",
            "config_name": args.config_name,
            "repo_id": args.repo_id,
            "asset_id": args.asset_id,
            "split_name": args.split,
            "split_manifest_sha256": sha256_file(args.episodes_file),
            "norm_stats_sha256": sha256_file(expected),
        }
        manifest_path = expected.with_name("norm_manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"ROBOSYN_NORM_MANIFEST={manifest_path}")
    print(f"ROBOSYN_NORM_STATS=OK path={expected}")


if __name__ == "__main__":
    main()
