#!/usr/bin/env python3
"""Pre-submission audit of submission/policy/robosyn_team.

Checks everything the organisers rely on when they run
``bash policy/robosyn_team/eval.sh <task> <setting>``:

* the adapter package exports get_model / eval / reset_model;
* the manifest covers all 10 official tasks with a supported family;
* every task resolves to a checkpoint source — with ``--strict`` (use before
  submitting) a Hugging Face repo *and* a pinned revision are required, because
  a ``local_dir`` outside the repository will not exist on the organisers' machine;
* referenced local checkpoints exist and look like the right format;
* the deploy YAML keeps the evaluator contract (expert check on, CPU env tensors,
  three camera keys) and eval.sh is executable.

    python scripts/validate_submission.py            # local development audit
    python scripts/validate_submission.py --strict   # gate before submitting
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT_ROOT / "submission_finals" / "policy" / "robosyn_team"
SUPPORTED = {"act", "dp", "smolvla", "pi0", "pi05"}
MARKERS = {"act": "config.json", "dp": "config.json", "smolvla": "config.json",
           "pi0": "params", "pi05": "params"}


def official_tasks() -> list[str]:
    tasks = []
    with (PROJECT_ROOT / "config" / "tasks.tsv").open(newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if row and not row[0].startswith("#") and row[2].startswith("RoboSynChallenge/"):
                tasks.append(row[0])
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strict", action="store_true", help="require a pinned Hugging Face checkpoint per task")
    parser.add_argument("--package", type=Path, default=None,
                        help="adapter directory to audit (default: submission_finals/policy/robosyn_team)")
    args = parser.parse_args()
    global PACKAGE
    if args.package is not None:
        PACKAGE = args.package.resolve()
    problems: list[str] = []
    notes: list[str] = []

    for name in ("__init__.py", "deploy_policy.py", "deploy_policy.yml", "eval.sh", "task_checkpoints.json"):
        if not (PACKAGE / name).is_file():
            problems.append(f"missing {name}")
    if problems:
        print(json.dumps({"status": "error", "problems": problems}, indent=2))
        return 1
    if not os.access(PACKAGE / "eval.sh", os.X_OK):
        problems.append("eval.sh is not executable")

    # Every package-relative import ("from .x import ...", "from . import x") must ship with the
    # package: some are lazy (runtime_guards is imported only when usr_args.runtime is set), so a
    # missing module would only fail on the organisers' machine, mid-evaluation.
    shipped = {p.stem for p in PACKAGE.glob("*.py")}
    for py in sorted(PACKAGE.glob("*.py")):
        text = py.read_text()
        wanted = set(re.findall(r"^\s*from \.(\w+) import", text, re.M))
        for names in re.findall(r"^\s*from \. import ([\w, ]+)", text, re.M):
            wanted.update(n.strip() for n in names.split(",") if n.strip())
        for mod in sorted(wanted - shipped):
            problems.append(f"{py.name} imports .{mod} but {mod}.py is not in the package")
    manifest_runtime = json.loads((PACKAGE / "task_checkpoints.json").read_text())
    if any("runtime" in {**manifest_runtime.get("defaults", {}).get("usr_args", {}), **e.get("usr_args", {})}
           for e in manifest_runtime.get("tasks", {}).values()) and "runtime_guards" not in shipped:
        problems.append("manifest sets usr_args.runtime but runtime_guards.py is not in the package")

    source = (PACKAGE / "deploy_policy.py").read_text()
    for symbol in ("def get_model", "def eval", "def reset_model"):
        if symbol not in source:
            problems.append(f"deploy_policy.py does not define {symbol.split()[-1]}")

    yaml_text = (PACKAGE / "deploy_policy.yml").read_text()
    for needle, message in (
        ("policy_name: robosyn_team", "deploy_policy.yml must set policy_name: robosyn_team"),
        ("eval_expert_check: true", "keep eval_expert_check: true (organiser protocol)"),
        ("device: cpu", "env tensors must stay on CPU (task experts call .numpy())"),
        ("cam_high", "eval_video_obs_keys should list the three cameras"),
    ):
        if needle not in yaml_text:
            problems.append(message)

    manifest = json.loads((PACKAGE / "task_checkpoints.json").read_text())
    if manifest.get("schema_version") != "robosyn.submission.v1":
        problems.append("unsupported manifest schema_version")
    tasks = manifest.get("tasks", {})
    expected = official_tasks()
    missing = [task for task in expected if task not in tasks]
    extra = [task for task in tasks if task not in expected]
    if missing:
        problems.append(f"manifest does not cover: {missing}")
    if extra:
        problems.append(f"manifest has unknown tasks: {extra}")

    families: dict[str, str] = {}
    for task, entry in tasks.items():
        spec = dict(manifest.get("defaults", {}))
        spec.update(entry)
        family = spec.get("family")
        families[task] = family
        if family not in SUPPORTED:
            problems.append(f"{task}: unsupported family {family!r}")
            continue
        repo, revision = spec.get("hf_repo"), spec.get("hf_revision")
        local_dir = spec.get("local_dir")
        marker = spec.get("checkpoint_marker", MARKERS.get(family, "config.json"))
        if local_dir:
            resolved = Path(local_dir)
            if not resolved.is_absolute():
                resolved = (PACKAGE / local_dir).resolve()
            if (resolved / marker).exists() or (resolved / "params").is_dir():
                notes.append(f"{task}: local checkpoint {resolved}")
            else:
                problems.append(f"{task}: local_dir has no {marker}: {resolved}")
        if args.strict:
            if not repo:
                problems.append(f"{task}: --strict requires hf_repo (local_dir does not exist for the organisers)")
            elif not revision:
                problems.append(f"{task}: --strict requires a pinned hf_revision for {repo}")
        elif not repo and not local_dir:
            problems.append(f"{task}: neither hf_repo nor local_dir")
        if family in {"pi0", "pi05"} and not spec.get("usr_args", {}).get("train_config_name"):
            problems.append(f"{task}: {family} needs usr_args.train_config_name")

    summary = {
        "status": "ok" if not problems else "error",
        "package": str(PACKAGE),
        "tasks": len(tasks),
        "families": families,
        "strict": args.strict,
        "notes": notes,
        "problems": problems,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
