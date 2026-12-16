#!/usr/bin/env python3
"""Validate artifact-lock coverage and optionally verify downloaded artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_resources(tasks_path: Path) -> tuple[dict[str, int], set[str]]:
    datasets = {}
    models = set()
    with tasks_path.open(newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row or row[0].startswith("#"):
                continue
            task, _difficulty, sim, real, baselines = row
            if sim.startswith("synth/"):
                continue  # multi-task pseudo tasks are built locally (build_multitask_datasets.py)
            datasets[sim] = 1000
            datasets[real] = 60
            for policy in baselines.split(","):
                prefix = {"act": "ACT", "dp": "DP", "smolvla": "SmolVLA"}.get(policy)
                if prefix:
                    models.add(f"RoboSynChallenge/{prefix}_sim_{task}")
    return datasets, models


def validate_lock(project_root: Path, verify_local: bool = False) -> dict:
    lock_path = project_root / "config/artifacts.lock.json"
    lock = json.loads(lock_path.read_text())
    expected_datasets, expected_models = expected_resources(project_root / "config/tasks.tsv")
    datasets = lock.get("datasets", {})
    models = lock.get("models", {})
    problems = []
    if set(datasets) != set(expected_datasets):
        problems.append(
            f"dataset coverage mismatch: missing={sorted(set(expected_datasets)-set(datasets))}, "
            f"extra={sorted(set(datasets)-set(expected_datasets))}"
        )
    if set(models) != expected_models:
        problems.append(
            f"model coverage mismatch: missing={sorted(expected_models-set(models))}, "
            f"extra={sorted(set(models)-expected_models)}"
        )
    for repo_id, episodes in expected_datasets.items():
        entry = datasets.get(repo_id, {})
        if not HEX40.fullmatch(str(entry.get("revision", ""))):
            problems.append(f"{repo_id}: invalid revision")
        if entry.get("episodes") != episodes:
            problems.append(f"{repo_id}: episodes must be {episodes}")
        if not isinstance(entry.get("files"), int) or entry["files"] <= 0:
            problems.append(f"{repo_id}: invalid file count")
        if not isinstance(entry.get("used_storage_bytes"), int) or entry["used_storage_bytes"] <= 0:
            problems.append(f"{repo_id}: invalid byte count")
    for repo_id in expected_models:
        entry = models.get(repo_id, {})
        if not HEX40.fullmatch(str(entry.get("revision", ""))):
            problems.append(f"{repo_id}: invalid revision")
        if entry.get("model_file") != "model.safetensors":
            problems.append(f"{repo_id}: unexpected model file")
        if not isinstance(entry.get("model_bytes"), int) or entry["model_bytes"] <= 0:
            problems.append(f"{repo_id}: invalid model byte count")
        if not HEX64.fullmatch(str(entry.get("model_sha256", ""))):
            problems.append(f"{repo_id}: invalid model SHA-256")

    verified_datasets = 0
    verified_models = 0
    if verify_local:
        data_root = project_root / "data/lerobot_dataset"
        checkpoint_root = project_root / "checkpoints"
        for repo_id, entry in datasets.items():
            root = data_root / repo_id
            if not root.is_dir():
                continue
            tree = root / ".cache/huggingface/trees" / f"{entry['revision']}.json"
            if not tree.is_file():
                problems.append(f"{repo_id}: local dataset lacks its locked Hub tree")
            else:
                tree_payload = json.loads(tree.read_text())
                if len(tree_payload.get("files", {})) != entry["files"]:
                    problems.append(f"{repo_id}: local Hub tree file count differs from lock")
                verified_datasets += 1
        for repo_id, entry in models.items():
            root = checkpoint_root / repo_id.removeprefix("RoboSynChallenge/")
            model_path = root / entry["model_file"]
            if not root.is_dir():
                continue
            if not model_path.is_file() or model_path.stat().st_size != entry["model_bytes"]:
                problems.append(f"{repo_id}: local model missing or wrong size")
            elif sha256_file(model_path) != entry["model_sha256"]:
                problems.append(f"{repo_id}: local model SHA-256 differs from lock")
            else:
                verified_models += 1
    summary = {
        "status": "ok" if not problems else "error",
        "datasets_locked": len(datasets),
        "models_locked": len(models),
        "dataset_bytes": sum(item.get("used_storage_bytes", 0) for item in datasets.values()),
        "model_bytes": sum(item.get("model_bytes", 0) for item in models.values()),
        "local_datasets_verified": verified_datasets,
        "local_models_verified": verified_models,
        "problems": problems,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--local", action="store_true", help="also hash downloaded model files")
    args = parser.parse_args()
    summary = validate_lock(args.project_root.resolve(), args.local)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
