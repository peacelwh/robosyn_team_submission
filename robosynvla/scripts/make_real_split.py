#!/usr/bin/env python3
"""Create or verify a deterministic, leakage-resistant public-real split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median


SCHEMA_VERSION = "robosyn.real_split.v1"
ALGORITHM = "sha256-order-v1"
SPLIT_NAMES = ("train", "validation", "public_test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON in {path}:{line_number}: {error}") from error
    return records


def stable_order(episode_indices: list[int], task: str, revision: str, seed: int) -> list[int]:
    def key(index: int) -> tuple[bytes, int]:
        message = f"{SCHEMA_VERSION}\0{task}\0{revision}\0{seed}\0{index}".encode()
        return hashlib.sha256(message).digest(), index

    return sorted(episode_indices, key=key)


def split_summary(indices: list[int], lengths: dict[int, int]) -> dict:
    values = [lengths[index] for index in indices]
    return {
        "episode_indices": sorted(indices),
        "episodes": len(indices),
        "frames": sum(values),
        "episode_frames_mean": mean(values) if values else None,
        "episode_frames_median": median(values) if values else None,
    }


def validate_payload(payload: dict, available: set[int] | None = None) -> None:
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported split schema: {payload.get('schema_version')!r}")
    splits = payload.get("splits")
    if not isinstance(splits, dict) or set(splits) != set(SPLIT_NAMES):
        raise ValueError(f"splits must contain exactly {SPLIT_NAMES}")
    seen: dict[int, str] = {}
    for name in SPLIT_NAMES:
        indices = splits[name].get("episode_indices")
        if not isinstance(indices, list) or not all(isinstance(value, int) for value in indices):
            raise ValueError(f"{name}.episode_indices must be a list of integers")
        if indices != sorted(indices) or len(indices) != len(set(indices)):
            raise ValueError(f"{name}.episode_indices must be sorted and unique")
        if splits[name].get("episodes") != len(indices):
            raise ValueError(f"{name}.episodes does not match episode_indices")
        for index in indices:
            if index in seen:
                raise ValueError(f"episode {index} overlaps {seen[index]} and {name}")
            seen[index] = name
    if available is not None and set(seen) != available:
        missing = sorted(available - set(seen))
        extra = sorted(set(seen) - available)
        raise ValueError(f"split coverage mismatch: missing={missing}, extra={extra}")


def build_payload(
    dataset: Path,
    *,
    task: str,
    repo_id: str,
    revision: str,
    seed: int,
    counts: tuple[int, int, int],
) -> dict:
    episodes_path = dataset / "meta" / "episodes.jsonl"
    info_path = dataset / "meta" / "info.json"
    derived_manifest = dataset / "derived_manifest.json"
    if not episodes_path.is_file() or not info_path.is_file():
        raise FileNotFoundError(f"LeRobot metadata missing under {dataset / 'meta'}")
    records = read_jsonl(episodes_path)
    lengths: dict[int, int] = {}
    for record in records:
        index = int(record["episode_index"])
        if index in lengths:
            raise ValueError(f"duplicate episode_index in source metadata: {index}")
        lengths[index] = int(record["length"])
    if any(value <= 0 for value in lengths.values()):
        raise ValueError("all episode lengths must be positive")
    if sum(counts) != len(lengths) or min(counts) <= 0:
        raise ValueError(
            f"split counts must be positive and sum to {len(lengths)}, got {counts}"
        )

    ordered = stable_order(list(lengths), task, revision, seed)
    train_end = counts[0]
    validation_end = train_end + counts[1]
    groups = {
        "train": ordered[:train_end],
        "validation": ordered[train_end:validation_end],
        "public_test": ordered[validation_end:],
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": ALGORITHM,
        "seed": seed,
        "task": task,
        "dataset_repo_id": repo_id,
        "source_revision": revision,
        "source_evidence": {
            "episodes_jsonl_sha256": sha256_file(episodes_path),
            "info_json_sha256": sha256_file(info_path),
            "derived_manifest_sha256": (
                sha256_file(derived_manifest) if derived_manifest.is_file() else None
            ),
        },
        "policy": {
            "purpose": "public demonstration development split; never an official score",
            "normalization_may_use": ["train"],
            "model_selection_may_use": ["validation"],
            "final_public_audit_may_use": ["public_test"],
        },
        "splits": {
            name: split_summary(indices, lengths) for name, indices in groups.items()
        },
    }
    validate_payload(payload, set(lengths))
    return payload


def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--train-episodes", type=int, default=48)
    parser.add_argument("--validation-episodes", type=int, default=6)
    parser.add_argument("--public-test-episodes", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    payload = build_payload(
        args.dataset.resolve(),
        task=args.task,
        repo_id=args.repo_id,
        revision=args.revision,
        seed=args.seed,
        counts=(args.train_episodes, args.validation_episodes, args.public_test_episodes),
    )
    if args.output.exists():
        existing = json.loads(args.output.read_text())
        validate_payload(existing)
        if existing != payload:
            raise ValueError(
                f"existing split differs from deterministic result: {args.output}; "
                "refusing to overwrite"
            )
        print(f"ROBOSYN_REAL_SPLIT=VERIFIED path={args.output}")
    elif args.verify:
        raise FileNotFoundError(f"split manifest does not exist: {args.output}")
    else:
        atomic_write(args.output, payload)
        print(f"ROBOSYN_REAL_SPLIT=CREATED path={args.output}")
    for name in SPLIT_NAMES:
        summary = payload["splits"][name]
        print(f"{name}: episodes={summary['episodes']} frames={summary['frames']}")


if __name__ == "__main__":
    main()
