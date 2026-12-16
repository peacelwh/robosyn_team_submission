#!/usr/bin/env python3
"""Run the pinned OpenPI trainer with its JAX cache kept inside this project."""

from __future__ import annotations

import os
import json
from pathlib import Path
import sys

from make_real_split import validate_payload
from domain_mix import expand_subset_episode_index, install_openpi_mixed_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NEEDLE = 'jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))'


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(
            f"Usage: {Path(sys.argv[0]).name} <policy-root> <openpi train arguments...>"
        )
    policy_root = Path(sys.argv[1]).expanduser().resolve()
    trainer = policy_root / "scripts" / "train.py"
    if not trainer.is_file():
        raise SystemExit(f"official OpenPI trainer is missing: {trainer}")
    source = trainer.read_text()
    occurrences = source.count(NEEDLE)
    if occurrences != 1:
        raise SystemExit(
            "official trainer JAX-cache line changed; refusing an unverified runtime patch "
            f"(expected once, found {occurrences})"
        )

    cache = Path(
        os.environ.get(
            "ROBOSYN_JAX_CACHE_PATH", str(PROJECT_ROOT / "data" / "cache" / "jax")
        )
    ).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    replacement = (
        'jax.config.update("jax_compilation_cache_dir", '
        f"{str(cache)!r})"
    )
    patched = source.replace(NEEDLE, replacement)
    # Restore into the CURRENT mesh.  A checkpoint saved on another device count (C2L@74999 was saved on a 2x2 mesh)
    # keeps its saved sharding after the orbax restore, and jit then refuses it ("Sharding passed to pjit does not
    # match").  device_put moves the restored train state onto this run's sharding.  ROBOSYN_RESHARD_RESTORE=0 disables.
    restore_line = "        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)\n"
    if os.environ.get("ROBOSYN_RESHARD_RESTORE", "1") != "0" and patched.count(restore_line) == 1:
        patched = patched.replace(
            restore_line,
            restore_line
            + "        train_state = jax.device_put(train_state, train_state_sharding)\n"
            + "        print('ROBOSYN_RESHARD_RESTORE: restored train state re-sharded into the current mesh', flush=True)\n",
        )

    sys.path.insert(0, str(policy_root / "src"))
    # Optional LeRobot video backend override (ROBOSYN_VIDEO_BACKEND=pyav): pods without the system FFmpeg libraries
    # that torchcodec needs can still decode through PyAV, which bundles its own FFmpeg.  Unset = LeRobot's default.
    video_backend = os.environ.get("ROBOSYN_VIDEO_BACKEND", "").strip()
    if video_backend:
        import lerobot.common.datasets.lerobot_dataset as _lds

        _orig_init = _lds.LeRobotDataset.__init__

        def _init_with_backend(self, *args, **kwargs):
            kwargs.setdefault("video_backend", video_backend)
            return _orig_init(self, *args, **kwargs)

        _lds.LeRobotDataset.__init__ = _init_with_backend
        print(f"ROBOSYN_VIDEO_BACKEND={video_backend}", flush=True)
    episodes_file = os.environ.get("ROBOSYN_EPISODES_FILE")
    mix_real_repo = os.environ.get("ROBOSYN_MIX_REAL_REPO")
    if episodes_file:
        split_name = os.environ.get("ROBOSYN_EPISODE_SPLIT", "train")
        split_path = Path(episodes_file).expanduser().resolve()
        payload = json.loads(split_path.read_text())
        validate_payload(payload)
        try:
            episode_indices = payload["splits"][split_name]["episode_indices"]
        except KeyError as error:
            raise ValueError(f"split {split_name!r} missing from {split_path}") from error
        if split_name != "train":
            raise ValueError("OpenPI training may only consume the real 'train' split")
        import openpi.training.data_loader as data_loader

        if mix_real_repo:
            mix_real_root = os.environ.get("ROBOSYN_MIX_REAL_ROOT")
            mix_real_ratio = os.environ.get("ROBOSYN_MIX_REAL_RATIO")
            if not mix_real_root or mix_real_ratio is None:
                raise ValueError(
                    "mixed OpenPI training requires ROBOSYN_MIX_REAL_ROOT and ROBOSYN_MIX_REAL_RATIO"
                )
            install_openpi_mixed_dataset(
                data_loader,
                real_repo_id=mix_real_repo,
                real_root=mix_real_root,
                real_episodes=episode_indices,
                real_ratio=float(mix_real_ratio),
            )
        else:
            original_dataset_class = data_loader.lerobot_dataset.LeRobotDataset

            def split_dataset(repo_id, *args, **kwargs):
                configured = kwargs.get("episodes")
                if configured not in (None, episode_indices):
                    raise ValueError("OpenPI data loader specified a conflicting episode subset")
                kwargs["episodes"] = episode_indices
                dataset = original_dataset_class(repo_id, *args, **kwargs)
                expand_subset_episode_index(dataset, episode_indices)
                return dataset

            data_loader.lerobot_dataset.LeRobotDataset = split_dataset
        print(
            f"ROBOSYN_EPISODE_SPLIT={split_name} episodes={len(episode_indices)} "
            f"manifest={split_path}"
        )
    if os.environ.get("ROBOSYN_TASK_WEIGHTS", "").strip() and not mix_real_repo:
        # Simulation-only multi-task training: re-weight tasks inside OpenPI's
        # dataset (the mixed path applies the same wrapper to its sim part).
        import openpi.training.data_loader as data_loader
        from task_weights import maybe_wrap

        original_create = data_loader.create_torch_dataset

        def create_weighted_dataset(data_config, action_horizon, model_config):
            dataset = original_create(data_config, action_horizon, model_config)
            inner = dataset._dataset if isinstance(dataset, data_loader.TransformedDataset) else dataset
            weighted = maybe_wrap(inner, Path(inner.root))
            if isinstance(dataset, data_loader.TransformedDataset):
                dataset._dataset = weighted
                return dataset
            return weighted

        data_loader.create_torch_dataset = create_weighted_dataset
    sys.argv = [str(trainer), *sys.argv[2:]]
    namespace = {
        "__name__": "__main__",
        "__file__": str(trainer),
        "__package__": None,
        "__cached__": None,
    }
    exec(compile(patched, str(trainer), "exec"), namespace)


if __name__ == "__main__":
    main()
