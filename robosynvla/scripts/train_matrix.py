#!/usr/bin/env python3
"""Plan and safely execute reproducible sim/real training ablations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path


SCHEMA_VERSION = "robosyn.train_matrix.v1"
POLICIES = ("act", "dp", "pi0", "pi05")
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")
GPU_IDS = re.compile(r"^[0-9]+(?:,[0-9]+)*$")
MANAGED_EXTRA_ARGS = ("--seed",)
SANITIZED_ENV = {
    "ROBOSYN_ALLOW_BUSY_GPU",
    "ROBOSYN_CHECKPOINT_ROOT",
    "ROBOSYN_CORE_ENV",
    "ROBOSYN_DATA_ROOT",
    "ROBOSYN_DATA_DOMAIN",
    "ROBOSYN_EPISODES_FILE",
    "ROBOSYN_EPISODE_SPLIT",
    "ROBOSYN_JAX_CACHE_PATH",
    "ROBOSYN_MAX_GPU_UTILIZATION",
    "ROBOSYN_MIN_FREE_MIB",
    "ROBOSYN_MIN_FREE_MIB_DEFAULT",
    "ROBOSYN_MIX_REAL_RATIO",
    "ROBOSYN_MIX_REAL_REPO",
    "ROBOSYN_MIX_REAL_ROOT",
    "ROBOSYN_MODEL_NAME",
    "ROBOSYN_OPENPI_DATA_HOME",
    "ROBOSYN_REAL_SPLIT_SEED",
    "ROBOSYN_REAL_SPLIT_MANIFEST",
    "ROBOSYN_REAL_SPLIT_NAME",
    "ROBOSYN_RECOMPUTE_NORM",
    "ROBOSYN_RUN_ROOT",
    "ROBOSYN_SKIP_VULKAN_GUARD",
    "ROBOSYN_TORCH_HOME",
    "ROBOSYN_TRAIN_CONFIG",
    "ROBOSYN_TRAIN_RUN_ID",
    "ROBOSYN_TRAIN_SEED",
    "ROBOSYN_UPSTREAM",
    "ROBOSYN_XDG_CACHE_HOME",
    "CUDA_VISIBLE_DEVICES",
    "JAX_PLATFORMS",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
}


def parse_csv_decimals(value: str) -> list[Decimal]:
    result: list[Decimal] = []
    for raw in value.split(","):
        try:
            ratio = Decimal(raw.strip())
        except InvalidOperation as error:
            raise ValueError(f"invalid real ratio: {raw!r}") from error
        if not ratio.is_finite() or not Decimal(0) <= ratio < Decimal(1):
            raise ValueError(f"real ratio must be in [0,1): {raw!r}")
        if ratio in result:
            raise ValueError(f"duplicate real ratio: {ratio}")
        result.append(ratio)
    if not result:
        raise ValueError("at least one real ratio is required")
    return result


def parse_csv_seeds(value: str) -> list[int]:
    result = []
    for raw in value.split(","):
        try:
            seed = int(raw.strip())
        except ValueError as error:
            raise ValueError(f"invalid training seed: {raw!r}") from error
        if seed < 0:
            raise ValueError("training seeds must be non-negative")
        if seed in result:
            raise ValueError(f"duplicate training seed: {seed}")
        result.append(seed)
    if not result:
        raise ValueError("at least one training seed is required")
    return result


def decimal_text(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    return "0" if text in {"-0", ""} else text


def ratio_tag(value: Decimal) -> str:
    if value == 0:
        return "sim"
    return f"real{decimal_text(value).replace('.', 'p')}"


def reject_managed_extra_args(extra_args: list[str]) -> None:
    for arg in extra_args:
        if any(arg == name or arg.startswith(f"{name}=") for name in MANAGED_EXTRA_ARGS):
            raise ValueError(f"{arg} is matrix-managed; use --seeds")


def canonical_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_plan(
    *,
    matrix_id: str,
    policy: str,
    task: str,
    gpu_ids: str,
    ratios: list[Decimal],
    seeds: list[int],
    split_seed: int,
    extra_args: list[str],
) -> dict:
    if not SAFE_ID.fullmatch(matrix_id):
        raise ValueError("matrix ID contains unsafe characters")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if not SAFE_ID.fullmatch(task):
        raise ValueError("task contains unsafe characters")
    if not GPU_IDS.fullmatch(gpu_ids) or len(gpu_ids.split(",")) != len(set(gpu_ids.split(","))):
        raise ValueError("GPU IDs must be a comma-separated list without duplicates")
    if split_seed < 0:
        raise ValueError("split seed must be non-negative")
    reject_managed_extra_args(extra_args)

    jobs = []
    for ratio in ratios:
        domain = "sim" if ratio == 0 else "mixed"
        tag = ratio_tag(ratio)
        for seed in seeds:
            run_id = f"{matrix_id}_{tag}_seed{seed}"
            model_name = f"{task}_{tag}_seed{seed}"
            environment = {
                "ROBOSYN_DATA_DOMAIN": domain,
                "ROBOSYN_MODEL_NAME": model_name,
                "ROBOSYN_REAL_SPLIT_SEED": str(split_seed),
                "ROBOSYN_TRAIN_RUN_ID": run_id,
                "ROBOSYN_TRAIN_SEED": str(seed),
            }
            if domain == "mixed":
                environment["ROBOSYN_MIX_REAL_RATIO"] = decimal_text(ratio)
            command = [
                "bash", "scripts/train.sh", policy, task, gpu_ids,
                "--seed", str(seed), *extra_args,
            ]
            jobs.append(
                {
                    "index": len(jobs),
                    "run_id": run_id,
                    "model_name": model_name,
                    "training_seed": seed,
                    "real_split_seed": split_seed,
                    "real_ratio": float(ratio),
                    "data_domain": domain,
                    "environment": environment,
                    "command": command,
                }
            )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "matrix_id": matrix_id,
        "policy": policy,
        "task": task,
        "gpu_ids": gpu_ids,
        "ratios": [float(value) for value in ratios],
        "training_seeds": seeds,
        "real_split_seed": split_seed,
        "extra_args": extra_args,
        "jobs": jobs,
    }
    payload["plan_sha256"] = canonical_hash(payload)
    return payload


def atomic_write_plan(path: Path, payload: dict) -> str:
    content = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"different matrix plan already exists: {path}")
        return "reused"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return "created"


def render_job(job: dict) -> str:
    assignments = " ".join(
        f"{key}={shlex.quote(value)}" for key, value in sorted(job["environment"].items())
    )
    return f"{assignments} {shlex.join(job['command'])}"


def manifest_status(
    project_root: Path,
    policy: str,
    task: str,
    job: dict,
    expected_plan_sha256: str | None = None,
) -> dict:
    manifest = (
        project_root / "runs" / "manifests" / "train" / task / policy
        / job["run_id"] / "run_manifest.json"
    )
    if not manifest.is_file():
        return {"status": "planned", "manifest": str(manifest)}
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"status": "invalid", "manifest": str(manifest), "error": str(error)}
    if payload.get("run_id") != job["run_id"]:
        return {"status": "invalid", "manifest": str(manifest), "error": "run_id mismatch"}
    if expected_plan_sha256 is not None:
        binding = payload.get("train_matrix")
        if not isinstance(binding, dict):
            return {
                "status": "invalid", "manifest": str(manifest),
                "error": "matrix binding missing",
            }
        if (
            binding.get("plan_sha256") != expected_plan_sha256
            or binding.get("job_index") != job["index"]
        ):
            return {
                "status": "invalid", "manifest": str(manifest),
                "error": "matrix binding mismatch",
            }
    return {
        "status": payload.get("status", "invalid"),
        "manifest": str(manifest),
        "exit_code": payload.get("exit_code"),
        "duration_seconds": payload.get("duration_seconds"),
    }


def execute_job(
    project_root: Path,
    plan_path: Path,
    policy: str,
    task: str,
    job: dict,
    *,
    plan_sha256: str,
    skip_succeeded: bool = False,
) -> None:
    manifest_dir = (
        project_root / "runs" / "manifests" / "train" / task / policy / job["run_id"]
    )
    status = manifest_status(project_root, policy, task, job, plan_sha256)
    if skip_succeeded and status["status"] == "succeeded":
        print(f"SKIP succeeded job={job['index']} run_id={job['run_id']}", flush=True)
        return
    if manifest_dir.exists():
        raise FileExistsError(f"run already has a manifest directory: {manifest_dir}")
    environment = os.environ.copy()
    for name in SANITIZED_ENV:
        environment.pop(name, None)
    environment.update(job["environment"])
    environment["ROBOSYN_TRAIN_MATRIX_PLAN"] = str(plan_path.resolve())
    environment["ROBOSYN_TRAIN_MATRIX_JOB_INDEX"] = str(job["index"])
    print(f"EXECUTE job={job['index']} run_id={job['run_id']}", flush=True)
    subprocess.run(job["command"], cwd=project_root, env=environment, check=True)


def task_rows(path: Path) -> dict[str, list[str]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            fields = line.split("\t")
            rows[fields[0]] = fields
    return rows


def check_readiness(project_root: Path, payload: dict) -> list[str]:
    problems = []
    rows = task_rows(project_root / "config/tasks.tsv")
    row = rows[payload["task"]]
    sim_repo_id, real_repo_id = row[2], row[3]
    data_root = project_root / "data/lerobot_dataset"
    sim_dir = data_root / sim_repo_id
    real_raw_dir = data_root / real_repo_id
    real_legacy_id = real_repo_id.replace("cobotmagic_Real_", "cobotmagic_RealJoint14Legacy_")
    real_legacy_dir = data_root / real_legacy_id
    split = (
        project_root / "data/splits" / payload["task"]
        / f"real_seed{payload['real_split_seed']}.json"
    )
    required = {"simulation dataset": sim_dir}
    if any(job["data_domain"] == "mixed" for job in payload["jobs"]):
        required.update({
            "raw real dataset": real_raw_dir,
            "aligned real dataset": real_legacy_dir,
            "real split manifest": split,
        })
    for label, path in required.items():
        if not path.exists():
            problems.append(f"missing {label}: {path}")

    policy = payload["policy"]
    if policy not in {"pi0", "pi05"}:
        return problems
    config = f"{policy}_base_robosynchallenge_full"
    assets = project_root / "runs" / policy / "assets" / config
    sim_norm = assets / sim_repo_id / "norm_stats.json"
    if not sim_norm.is_file():
        problems.append(f"missing sim norm asset: {sim_norm}")
    if policy == "pi05":
        base = project_root / "data/cache/openpi/openpi-assets/checkpoints/pi05_base/params"
        lock = project_root / "config/openpi_pi05_base.lock.json"
        if not base.is_dir() or not lock.is_file():
            problems.append("OpenPI pi05_base cache or lock is missing")
    if not split.is_file():
        return problems
    seen_ratios = set()
    for job in payload["jobs"]:
        ratio = Decimal(str(job["real_ratio"]))
        if ratio == 0 or ratio in seen_ratios:
            continue
        seen_ratios.add(ratio)
        asset_id = f"{sim_repo_id}__mix_{ratio_tag(ratio)}_train_seed{payload['real_split_seed']}"
        norm = assets / asset_id / "norm_stats.json"
        if not norm.is_file():
            problems.append(f"missing mixed norm asset ratio={ratio}: {norm}")
            continue
        result = subprocess.run(
            [
                sys.executable, str(project_root / "scripts/validate_norm_asset.py"),
                "--norm-file", str(norm), "--data-domain", "mixed",
                "--split-manifest", str(split), "--split", "train",
                "--real-ratio", decimal_text(ratio),
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            problems.append(f"invalid mixed norm asset ratio={ratio}: {detail}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("task")
    parser.add_argument("gpu_ids")
    parser.add_argument("--matrix-id", required=True)
    parser.add_argument("--real-ratios", default="0,0.01,0.05,0.1,0.2")
    parser.add_argument("--seeds", default="1000,2000,3000")
    parser.add_argument("--real-split-seed", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--execute-index", type=int)
    execution.add_argument("--execute-all", action="store_true")
    execution.add_argument("--status", action="store_true")
    execution.add_argument("--check-ready", action="store_true")
    args, extra_args = parser.parse_known_args()

    project_root = Path(__file__).resolve().parents[1]
    if args.task not in task_rows(project_root / "config/tasks.tsv"):
        raise SystemExit(f"unknown official task: {args.task}")
    if extra_args and extra_args[0] != "--":
        raise SystemExit(
            f"unrecognized matrix argument {extra_args[0]!r}; put trainer arguments after --"
        )
    extra_args = extra_args[1:] if extra_args else []
    try:
        payload = build_plan(
            matrix_id=args.matrix_id,
            policy=args.policy,
            task=args.task,
            gpu_ids=args.gpu_ids,
            ratios=parse_csv_decimals(args.real_ratios),
            seeds=parse_csv_seeds(args.seeds),
            split_seed=args.real_split_seed,
            extra_args=extra_args,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    output = args.output or (
        project_root / "runs" / "plans" / "train" / args.task / args.policy
        / f"{args.matrix_id}.json"
    )
    try:
        state = atomic_write_plan(output, payload)
    except FileExistsError as error:
        raise SystemExit(str(error)) from error
    print(
        f"ROBOSYN_TRAIN_MATRIX={state} path={output} jobs={len(payload['jobs'])} "
        f"sha256={payload['plan_sha256']}"
    )
    for job in payload["jobs"]:
        print(f"[{job['index']:02d}] {render_job(job)}")

    if args.status:
        counts: dict[str, int] = {}
        for job in payload["jobs"]:
            state = manifest_status(
                project_root, args.policy, args.task, job, payload["plan_sha256"]
            )
            counts[state["status"]] = counts.get(state["status"], 0) + 1
            print(
                f"STATUS job={job['index']} run_id={job['run_id']} "
                f"status={state['status']} manifest={state['manifest']}"
            )
        print(f"ROBOSYN_TRAIN_MATRIX_STATUS={json.dumps(counts, sort_keys=True)}")
    elif args.check_ready:
        problems = check_readiness(project_root, payload)
        if problems:
            for problem in problems:
                print(f"NOT_READY {problem}")
            raise SystemExit(
                f"ROBOSYN_TRAIN_MATRIX_READY=NO static_problems={len(problems)}"
            )
        print(
            "ROBOSYN_TRAIN_MATRIX_READY=YES static_prerequisites=verified "
            "transient_gpu_gate=deferred"
        )

    if args.execute_index is not None:
        if not 0 <= args.execute_index < len(payload["jobs"]):
            raise SystemExit(f"execute index out of range: {args.execute_index}")
        try:
            execute_job(
                project_root, output, args.policy, args.task,
                payload["jobs"][args.execute_index], plan_sha256=payload["plan_sha256"],
            )
        except (FileExistsError, subprocess.CalledProcessError) as error:
            raise SystemExit(str(error)) from error
    elif args.execute_all:
        for job in payload["jobs"]:
            try:
                execute_job(
                    project_root, output, args.policy, args.task, job,
                    plan_sha256=payload["plan_sha256"], skip_succeeded=True,
                )
            except (FileExistsError, subprocess.CalledProcessError) as error:
                raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
