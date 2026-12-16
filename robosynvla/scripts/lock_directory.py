#!/usr/bin/env python3
"""Create a deterministic, content-addressed lock for a local directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--check", action="store_true", help="validate without rewriting")
    args = parser.parse_args()

    root = args.directory.resolve()
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")

    files = []
    tree_digest = hashlib.sha256()
    total_bytes = 0
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        digest = sha256_file(path)
        record = {"path": relative, "bytes": size, "sha256": digest}
        files.append(record)
        total_bytes += size
        tree_digest.update(relative.encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(str(size).encode("ascii"))
        tree_digest.update(b"\0")
        tree_digest.update(digest.encode("ascii"))
        tree_digest.update(b"\n")

    payload = {
        "schema_version": "robosyn.directory_lock.v1",
        "asset_id": args.asset_id,
        "source": args.source,
        "files": files,
        "summary": {
            "files": len(files),
            "bytes": total_bytes,
            "tree_sha256": tree_digest.hexdigest(),
        },
    }
    if args.check:
        if not args.output.is_file():
            raise SystemExit(f"lock file does not exist: {args.output}")
        recorded = json.loads(args.output.read_text(encoding="utf-8"))
        if recorded != payload:
            raise SystemExit(f"directory does not match lock: {args.output}")
        print(json.dumps({**payload["summary"], "status": "ok"}, sort_keys=True))
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{args.output.name}.", dir=args.output.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, args.output)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)

    print(json.dumps(payload["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
