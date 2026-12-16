#!/usr/bin/env python3
"""Validate that an OpenPI norm asset matches its exact training protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norm-file", required=True, type=Path)
    parser.add_argument("--data-domain", required=True, choices=("real", "mixed"))
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--real-ratio", type=float)
    parser.add_argument("--real-time-scale", type=float, default=1.0)
    args = parser.parse_args()
    if not args.norm_file.is_file():
        raise FileNotFoundError(args.norm_file)
    name = "mix_norm_manifest.json" if args.data_domain == "mixed" else "norm_manifest.json"
    manifest_path = args.norm_file.with_name(name)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"norm provenance is missing: {manifest_path}")
    payload = json.loads(manifest_path.read_text())
    expected_schema = (
        "robosyn.openpi_mixed_norm.v1"
        if args.data_domain == "mixed"
        else "robosyn.openpi_split_norm.v1"
    )
    if payload.get("schema_version") != expected_schema:
        raise ValueError(f"unexpected norm manifest schema: {payload.get('schema_version')!r}")
    if payload.get("norm_stats_sha256") != sha256_file(args.norm_file):
        raise ValueError("norm_stats SHA-256 does not match provenance")
    split_key = "real_split_sha256" if args.data_domain == "mixed" else "split_manifest_sha256"
    if payload.get(split_key) != sha256_file(args.split_manifest):
        raise ValueError("norm stats were computed from a different split manifest")
    name_key = "real_split_name" if args.data_domain == "mixed" else "split_name"
    if payload.get(name_key) != args.split:
        raise ValueError("norm stats were computed from a different split name")
    if args.data_domain == "mixed":
        if args.real_ratio is None:
            raise ValueError("--real-ratio is required for mixed norm validation")
        if abs(float(payload.get("requested_real_ratio")) - args.real_ratio) > 1e-12:
            raise ValueError("norm stats were computed with a different real ratio")
        if abs(float(payload.get("real_time_scale", 1.0)) - args.real_time_scale) > 1e-9:
            raise ValueError("norm stats were computed with a different real time scale")
    print(f"ROBOSYN_NORM_ASSET=VERIFIED path={args.norm_file}")


if __name__ == "__main__":
    main()
