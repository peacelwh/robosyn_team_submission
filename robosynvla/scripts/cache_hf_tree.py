#!/usr/bin/env python3
"""Cache an authoritative Hugging Face repository tree beside a local download."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi


def build_tree(info) -> dict:
    files = {}
    for sibling in info.siblings:
        if sibling.size is None:
            raise ValueError(f"Hub did not return a size for {sibling.rfilename}")
        metadata = {"size": int(sibling.size), "blob_id": sibling.blob_id}
        if sibling.lfs is not None:
            metadata["lfs_sha256"] = sibling.lfs.sha256
        files[sibling.rfilename] = metadata
    return {
        "format_version": 1,
        "repo_id": info.id,
        "revision": info.sha,
        "last_modified": info.last_modified.isoformat() if info.last_modified else None,
        "files": dict(sorted(files.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id")
    parser.add_argument("repo_type", choices=("dataset", "model"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expected-revision")
    args = parser.parse_args()

    endpoint = os.environ.get("ROBOSYN_HF_ENDPOINT", "https://huggingface.co")
    api = HfApi(endpoint=endpoint)
    if args.repo_type == "dataset":
        info = api.dataset_info(args.repo_id, revision=args.expected_revision, files_metadata=True)
    else:
        info = api.model_info(args.repo_id, revision=args.expected_revision, files_metadata=True)
    if args.expected_revision and info.sha != args.expected_revision:
        raise SystemExit(
            f"resolved revision {info.sha} does not match expected {args.expected_revision}"
        )
    tree = build_tree(info)
    output = args.destination / ".cache/huggingface/trees" / f"{info.sha}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(tree, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    total_bytes = sum(item["size"] for item in tree["files"].values())
    print(
        f"cached Hub tree: repo={args.repo_id} revision={info.sha} "
        f"files={len(tree['files'])} bytes={total_bytes} path={output}"
    )


if __name__ == "__main__":
    main()
