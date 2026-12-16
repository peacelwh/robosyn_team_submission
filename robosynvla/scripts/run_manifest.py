#!/usr/bin/env python3
"""Create and finalize reproducible RoboSynVLA run manifests."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_VERSION = "robosyn.run_manifest.v3"
FREEZE_FILES = {
    "core": "environment/core.freeze.txt",
    "act": "environment/act.freeze.txt",
    "dp": "environment/dp.freeze.txt",
    "pi0": "environment/pi0.freeze.txt",
    "pi05": "environment/pi05.freeze.txt",
    # SmolVLA runs its worker in the core environment (LeRobot >= 0.4 + transformers 4.x).
    "smolvla": "environment/core.freeze.txt",
    # Submission router: the family environment is recorded in the eval command itself.
    "robosyn_team": "environment/core.freeze.txt",
}
ENV_PATHS = {
    "core": ".conda/robosyn",
    "act": "upstream/policy/act/.venv",
    "dp": "upstream/policy/dp/.venv",
    "pi0": "upstream/policy/pi0/.venv",
    "pi05": "upstream/policy/pi05/.venv",
    "smolvla": ".conda/robosyn",
    "robosyn_team": ".conda/robosyn",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(command: list[str], cwd: Path) -> tuple[int, str]:
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    except OSError:
        return 127, ""
    return result.returncode, result.stdout.strip()


def command_sha256(command: list[str], cwd: Path) -> str | None:
    try:
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE)
    except OSError:
        return None
    digest = hashlib.sha256()
    assert process.stdout is not None
    for chunk in iter(lambda: process.stdout.read(1024 * 1024), b""):
        digest.update(chunk)
    if process.wait() != 0:
        return None
    return digest.hexdigest()


def git_state(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False}
    inside_status, inside = command_output(["git", "rev-parse", "--is-inside-work-tree"], path)
    if inside_status != 0 or inside != "true":
        return {"path": str(path), "exists": True, "is_git_worktree": False}
    head_status, head = command_output(["git", "rev-parse", "--verify", "HEAD"], path)
    status_code, porcelain = command_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"], path
    )
    return {
        "path": str(path),
        "exists": True,
        "is_git_worktree": True,
        "head": head if head_status == 0 else None,
        "unborn_head": head_status != 0,
        "status_porcelain": porcelain.splitlines() if status_code == 0 and porcelain else [],
        "staged_diff_sha256": command_sha256(["git", "diff", "--cached", "--binary"], path),
        "unstaged_diff_sha256": command_sha256(["git", "diff", "--binary"], path),
    }


def environment_state(project_root: Path, name: str) -> dict:
    env_path = project_root / ENV_PATHS[name]
    freeze_path = project_root / FREEZE_FILES[name]
    python_path = env_path / "bin/python"
    version = None
    if python_path.exists():
        status, output = command_output([str(python_path), "--version"], project_root)
        version = output if status == 0 else None
    return {
        "name": name,
        "path": str(env_path),
        "exists": env_path.is_dir(),
        "python_version": version,
        "freeze_file": str(freeze_path),
        "freeze_sha256": sha256_file(freeze_path) if freeze_path.is_file() else None,
    }


def gpu_state(gpu_ids: str, project_root: Path) -> list[dict]:
    requested = {int(value) for value in gpu_ids.split(",")}
    fields = "index,name,uuid,driver_version,memory.total"
    status, output = command_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        project_root,
    )
    if status != 0:
        return []
    rows = []
    for values in csv.reader(output.splitlines()):
        if len(values) != 5:
            continue
        index = int(values[0].strip())
        if index in requested:
            rows.append(
                {
                    "physical_index": index,
                    "name": values[1].strip(),
                    "uuid": values[2].strip(),
                    "driver_version": values[3].strip(),
                    "memory_total_mib": int(values[4].strip()),
                }
            )
    return rows


def task_dataset(project_root: Path, task: str, data_domain: str) -> str | None:
    path = project_root / "config/tasks.tsv"
    if not path.is_file():
        return None
    with path.open(newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if row and not row[0].startswith("#") and row[0] == task:
                return row[2 if data_domain == "sim" else 3]
    return None


def locked_artifacts(project_root: Path, policy: str, task: str, data_domain: str) -> dict:
    path = project_root / "config/artifacts.lock.json"
    if not path.is_file():
        return {"lock_file": str(path), "lock_sha256": None}
    payload = json.loads(path.read_text())
    domains = ("sim", "real") if data_domain == "mixed" else (data_domain,)
    dataset_ids = [task_dataset(project_root, task, domain) for domain in domains]
    dataset_ids = [dataset_id for dataset_id in dataset_ids if dataset_id]
    model_id = f"RoboSynChallenge/{policy.upper()}_sim_{task}" if policy in {"act", "dp"} else None
    return {
        "lock_file": str(path),
        "lock_sha256": sha256_file(path),
        "dataset_ids": dataset_ids,
        "dataset_locks": {
            dataset_id: payload.get("datasets", {}).get(dataset_id)
            for dataset_id in dataset_ids
        },
        "model_id": model_id,
        "model_lock": payload.get("models", {}).get(model_id) if model_id else None,
    }


def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def split_manifest_state(path: Path | None) -> dict | None:
    if path is None:
        return None
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"data split manifest does not exist: {resolved}")
    payload = json.loads(resolved.read_text())
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
        "schema_version": payload.get("schema_version"),
        "source_revision": payload.get("source_revision"),
        "split_name": None,
        "episode_indices": None,
    }


def matrix_plan_state(
    path: Path | None,
    job_index: int | None,
    *,
    run_id: str,
    policy: str,
    task: str,
    data_domain: str,
    model: str | None,
) -> dict | None:
    if path is None and job_index is None:
        return None
    if path is None or job_index is None:
        raise ValueError("--matrix-plan and --matrix-job-index must be provided together")
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"training matrix plan does not exist: {resolved}")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    claimed_sha = payload.get("plan_sha256")
    content = dict(payload)
    content.pop("plan_sha256", None)
    calculated_sha = hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if claimed_sha != calculated_sha:
        raise ValueError(f"training matrix plan hash is invalid: {resolved}")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list) or not 0 <= job_index < len(jobs):
        raise ValueError(f"matrix job index is out of range: {job_index}")
    job = jobs[job_index]
    expected = {
        "index": job_index,
        "run_id": run_id,
        "data_domain": data_domain,
    }
    if policy in {"pi0", "pi05"}:
        expected["model_name"] = model
    mismatches = {
        key: (job.get(key), value)
        for key, value in expected.items()
        if job.get(key) != value
    }
    if payload.get("policy") != policy:
        mismatches["policy"] = (payload.get("policy"), policy)
    if payload.get("task") != task:
        mismatches["task"] = (payload.get("task"), task)
    if mismatches:
        raise ValueError(f"run does not match matrix job {job_index}: {mismatches}")
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "file_sha256": sha256_file(resolved),
        "plan_sha256": calculated_sha,
        "schema_version": payload.get("schema_version"),
        "matrix_id": payload.get("matrix_id"),
        "job_index": job_index,
        "training_seed": job.get("training_seed"),
        "real_ratio": job.get("real_ratio"),
    }


def start_manifest(args: argparse.Namespace) -> None:
    project_root = args.project_root.resolve()
    if args.output.exists():
        raise ValueError(f"manifest already exists: {args.output}")
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("run command is required after --")
    environments = [environment_state(project_root, args.policy)]
    if args.policy != "core":
        environments.append(environment_state(project_root, "core"))
    data_split_manifest = getattr(args, "data_split_manifest", None)
    data_split_name = getattr(args, "data_split_name", None)
    split_state = split_manifest_state(data_split_manifest)
    if split_state is not None:
        if not data_split_name:
            raise ValueError("--data-split-name is required with --data-split-manifest")
        split_state["split_name"] = data_split_name
        try:
            selected = json.loads(data_split_manifest.read_text())["splits"][data_split_name]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"split {data_split_name!r} is missing from {data_split_manifest}"
            ) from error
        split_state["episode_indices"] = selected.get("episode_indices")
        split_state["episodes"] = selected.get("episodes")
        split_state["frames"] = selected.get("frames")
    matrix_state = matrix_plan_state(
        getattr(args, "matrix_plan", None),
        getattr(args, "matrix_job_index", None),
        run_id=args.run_id,
        policy=args.policy,
        task=args.task,
        data_domain=args.data_domain,
        model=args.model,
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": args.run_id,
        "kind": args.kind,
        "status": "running",
        "started_at_utc": utc_now(),
        "task": args.task,
        "policy": args.policy,
        "data_domain": args.data_domain,
        "data_adapter": args.data_adapter,
        "dataset_repo_id": args.dataset_repo_id,
        "data_split": split_state,
        "train_matrix": matrix_state,
        "setting": args.setting,
        "evaluation_scope": args.evaluation_scope,
        "model": args.model,
        "gpu_ids": args.gpu_ids,
        "command": command,
        "working_directory": str(args.working_directory.resolve()),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "kernel": platform.release(),
        },
        "gpus": gpu_state(args.gpu_ids, project_root),
        "environments": environments,
        "repositories": {
            "project": git_state(project_root),
            "upstream": git_state(project_root / "upstream"),
            "embodichain": git_state(project_root / "EmbodiChain"),
        },
        "artifacts_lock": locked_artifacts(project_root, args.policy, args.task, args.data_domain),
    }
    atomic_write(args.output, payload)
    print(f"created running manifest: {args.output}")


def finish_manifest(args: argparse.Namespace) -> None:
    payload = json.loads(args.output.read_text())
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported run manifest schema")
    if payload.get("status") != "running":
        raise ValueError(f"manifest status is already {payload.get('status')!r}")
    ended_at = datetime.now(timezone.utc)
    started_at = datetime.fromisoformat(payload["started_at_utc"])
    payload.update(
        {
            "status": "succeeded" if args.exit_code == 0 else "failed",
            "exit_code": args.exit_code,
            "ended_at_utc": ended_at.isoformat(),
            "duration_seconds": (ended_at - started_at).total_seconds(),
            "outputs": [],
        }
    )
    for path in args.artifact:
        resolved = path.resolve()
        payload["outputs"].append(
            {
                "path": str(resolved),
                "exists": resolved.is_file(),
                "bytes": resolved.stat().st_size if resolved.is_file() else None,
                "sha256": sha256_file(resolved) if resolved.is_file() else None,
            }
        )
    atomic_write(args.output, payload)
    print(f"finalized {payload['status']} manifest: {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    start = subparsers.add_parser("start")
    start.add_argument("--output", required=True, type=Path)
    start.add_argument("--project-root", required=True, type=Path)
    start.add_argument("--working-directory", required=True, type=Path)
    start.add_argument("--run-id", required=True)
    start.add_argument("--kind", required=True, choices=("train", "eval", "collect"))
    start.add_argument("--task", required=True)
    start.add_argument("--policy", required=True, choices=tuple(FREEZE_FILES))
    start.add_argument("--data-domain", choices=("sim", "real", "mixed"), default="sim")
    start.add_argument("--data-adapter", default="none")
    start.add_argument("--dataset-repo-id")
    start.add_argument("--data-split-manifest", type=Path)
    start.add_argument("--data-split-name", choices=("train", "validation", "public_test"))
    start.add_argument("--matrix-plan", type=Path)
    start.add_argument("--matrix-job-index", type=int)
    start.add_argument("--setting")
    start.add_argument("--evaluation-scope")
    start.add_argument("--model")
    start.add_argument("--gpu-ids", required=True)
    start.add_argument("command", nargs=argparse.REMAINDER)
    start.set_defaults(func=start_manifest)

    finish = subparsers.add_parser("finish")
    finish.add_argument("--output", required=True, type=Path)
    finish.add_argument("--exit-code", required=True, type=int)
    finish.add_argument("--artifact", action="append", default=[], type=Path)
    finish.set_defaults(func=finish_manifest)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
