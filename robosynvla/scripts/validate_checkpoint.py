#!/usr/bin/env python3
"""Validate a downloaded model file against config/artifacts.lock.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id")
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=PROJECT_ROOT / "config" / "artifacts.lock.json",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    lock = json.loads(args.lock_file.expanduser().resolve().read_text())
    record = lock.get("models", {}).get(args.repo_id)
    if record is None:
        raise SystemExit(f"model is not audited in {args.lock_file}: {args.repo_id}")
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    model = checkpoint_dir / record["model_file"]
    if not model.is_file():
        raise SystemExit(f"model file is missing: {model}")
    actual_bytes = model.stat().st_size
    actual_sha256 = sha256(model)
    expected_bytes = int(record["model_bytes"])
    expected_sha256 = record["model_sha256"]
    valid = actual_bytes == expected_bytes and actual_sha256 == expected_sha256
    print(
        json.dumps(
            {
                "status": "ok" if valid else "mismatch",
                "repo_id": args.repo_id,
                "revision": record["revision"],
                "model": str(model),
                "bytes": actual_bytes,
                "expected_bytes": expected_bytes,
                "sha256": actual_sha256,
                "expected_sha256": expected_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
