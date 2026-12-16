#!/usr/bin/env python3
"""Serve one project OpenPI checkpoint over WebSocket.

This keeps the large PI0/PI0.5 model on a compute server while DexSim renders
on a separate graphics workstation.  ``--check-only`` validates paths and
normalization assets without loading model weights or opening a port.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def prepend(paths: list[Path]) -> None:
    for path in reversed(paths):
        value = str(path)
        if path.exists() and value not in sys.path:
            sys.path.insert(0, value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def validate_checkpoint(checkpoint: Path) -> tuple[str, Path]:
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoint}")
    params = checkpoint / "params"
    if not (params / "_METADATA").is_file() or not (params / "manifest.ocdbt").is_file():
        raise ValueError(f"incomplete Orbax params checkpoint: {params}")
    norm_files = sorted((checkpoint / "assets").rglob("norm_stats.json"))
    if len(norm_files) != 1:
        raise ValueError(
            f"expected exactly one norm_stats.json below {checkpoint / 'assets'}, "
            f"found {len(norm_files)}"
        )
    asset_id = norm_files[0].parent.relative_to(checkpoint / "assets").as_posix()
    return asset_id, norm_files[0]


def main() -> None:
    args = parse_args()
    upstream = args.upstream_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be from 1 to 65535")
    policy_root = upstream / "policy" / "pi05"
    prepend(
        [
            upstream,
            upstream / "policy",
            policy_root,
            policy_root / "src",
            policy_root / "packages" / "openpi-client" / "src",
        ]
    )

    asset_id, norm_file = validate_checkpoint(checkpoint)
    from openpi.training import config as training_config

    config = training_config.get_config(args.config)
    summary = {
        "status": "ok",
        "config": config.name,
        "checkpoint": str(checkpoint),
        "asset_id": asset_id,
        "norm_stats": str(norm_file),
        "host": args.host,
        "port": args.port,
    }
    if args.check_only:
        print(json.dumps(summary, indent=2))
        return

    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import checkpoints

    norm_stats = checkpoints.load_norm_stats(checkpoint / "assets", asset_id)
    policy = policy_config.create_trained_policy(
        config,
        checkpoint,
        norm_stats=norm_stats,
    )
    metadata = dict(policy.metadata)
    metadata["robosyn_checkpoint"] = {
        "config": config.name,
        "model": checkpoint.parent.name,
        "step": int(checkpoint.name),
        "path": str(checkpoint),
        "asset_id": asset_id,
    }
    print(json.dumps({**summary, "status": "serving"}, indent=2), flush=True)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("OpenPI checkpoint server stopped.", flush=True)
