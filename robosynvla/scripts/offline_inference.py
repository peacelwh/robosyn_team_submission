#!/usr/bin/env python3
"""Run one ACT or DP action on a local RoboSynChallenge dataset frame."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = os.environ.get(
    "ROBOSYN_HF_HOME", str(PROJECT_ROOT / "data" / "cache" / "huggingface")
)
os.environ["TORCH_HOME"] = os.environ.get(
    "ROBOSYN_TORCH_HOME", str(PROJECT_ROOT / "data" / "cache" / "torch")
)
os.environ["XDG_CACHE_HOME"] = os.environ.get(
    "ROBOSYN_XDG_CACHE_HOME", str(PROJECT_ROOT / "data" / "cache" / "xdg")
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("act", "dp"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--repo-id")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--video-backend", default="pyav")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    # Import after project cache variables have been fixed.
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    policy_root = PROJECT_ROOT / "upstream"
    for path in (policy_root, policy_root / "policy", PROJECT_ROOT / "EmbodiChain"):
        sys.path.insert(0, str(path))
    if args.policy == "act":
        from policy.act.deploy_policy import get_model

        image_attr = "act_image_keys"
        device_attr = "act_device"
    else:
        from policy.dp.deploy_policy import get_model

        image_attr = "dp_image_keys"
        device_attr = "dp_device"

    checkpoint = args.checkpoint.expanduser().resolve()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not (checkpoint / "config.json").is_file():
        raise SystemExit(f"checkpoint config is missing: {checkpoint / 'config.json'}")
    if not (dataset_dir / "meta" / "info.json").is_file():
        raise SystemExit(f"dataset metadata is missing: {dataset_dir / 'meta/info.json'}")
    if args.frame_index < 0:
        raise SystemExit("--frame-index must be non-negative")

    torch.set_num_threads(args.threads)
    repo_id = args.repo_id or f"{dataset_dir.parent.name}/{dataset_dir.name}"
    dataset = LeRobotDataset(
        repo_id,
        root=dataset_dir,
        video_backend=args.video_backend,
    )
    if args.frame_index >= len(dataset):
        raise SystemExit(
            f"--frame-index {args.frame_index} is outside dataset length {len(dataset)}"
        )
    sample = dataset[args.frame_index]

    load_started = time.perf_counter()
    model = get_model(
        {
            "checkpoint_path": str(checkpoint),
            "device": args.device,
            f"{args.policy}_step": 1,
        }
    )
    load_seconds = time.perf_counter() - load_started
    image_keys: list[str] = getattr(model, image_attr)
    if "observation.qpos" in sample:
        state = sample["observation.qpos"]
        state_adapter = "legacy_sim_qpos14"
    elif "observation.state" in sample:
        state = sample["observation.state"]
        if state.shape[-1] == 32:
            indices = (*range(7), *range(16, 23))
            state = state[list(indices)]
            state_adapter = "real_joint14_indices_0:7+16:23"
        elif state.shape[-1] == 14:
            state_adapter = "canonical_joint14"
        else:
            raise ValueError(f"unsupported observation.state shape: {tuple(state.shape)}")
    else:
        raise KeyError("dataset frame has neither observation.qpos nor observation.state")
    batch = {"observation.state": state.unsqueeze(0)}
    for image_key in image_keys:
        if image_key in sample:
            source_key = image_key
        else:
            camera = image_key.removeprefix("observation.images.")
            source_key = f"{camera}.color"
        if source_key not in sample:
            raise KeyError(f"dataset frame is missing {source_key!r}")
        batch[image_key] = sample[source_key].unsqueeze(0)

    model.reset()
    infer_started = time.perf_counter()
    with torch.inference_mode():
        action = model.select_action(batch)
    inference_seconds = time.perf_counter() - infer_started
    finite = bool(torch.isfinite(action).all())
    result = {
        "status": "ok" if finite else "non_finite_action",
        "policy": args.policy,
        "checkpoint": str(checkpoint),
        "dataset_dir": str(dataset_dir),
        "repo_id": repo_id,
        "state_adapter": state_adapter,
        "frame_index": args.frame_index,
        "device": str(getattr(model, device_attr)),
        "state_shape": list(batch["observation.state"].shape),
        "image_shapes": {key: list(batch[key].shape) for key in image_keys},
        "action_shape": list(action.shape),
        "action_min": float(action.min()),
        "action_max": float(action.max()),
        "finite": finite,
        "model_load_seconds": round(load_seconds, 6),
        "inference_seconds": round(inference_seconds, 6),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
