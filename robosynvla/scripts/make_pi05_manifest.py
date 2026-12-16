#!/usr/bin/env python3
"""Write a task manifest that routes every official task to ONE π0.5 checkpoint.

This is the submission shape for the team's multi-task model: a single set of
weights evaluated on all 10 tasks (the task is selected by the language prompt
the evaluator reads from each task's gym_config).

Local evaluation of an exported checkpoint (absolute local_dir, nothing is
downloaded):

    python scripts/make_pi05_manifest.py --local-dir exports/pi05_all10_sim_seed1000_10000_bf16 \\
        --out runs/manifests/pi05_all10_sim_10k.json
    ROBOSYN_TASK_MANIFEST=runs/manifests/pi05_all10_sim_10k.json \\
        bash scripts/submission_check_all_tasks.sh random 20 0,1,2,3

Final submission (replace the packaged manifest; --strict validation requires a
pinned revision):

    python scripts/make_pi05_manifest.py --hf-repo <org>/<repo> --hf-revision <sha> \\
        --out submission/policy/robosyn_team/task_checkpoints.json

Per-task routing (the FAQ allows a different checkpoint per task): --route sends one
task to another checkpoint, given as a local export directory or as <org>/<repo>@<sha>
(two commits of the same repo work, each repo@revision is downloaded once):

    python scripts/make_pi05_manifest.py --hf-repo <org>/<repo> --hf-revision <sha_c3> \\
        --route drawer_open_place=<org>/<repo>@<sha_d1> --out .../task_checkpoints.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGED = PROJECT_ROOT / "submission" / "policy" / "robosyn_team" / "task_checkpoints.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--local-dir", type=Path, help="exported checkpoint directory (params/ + assets/)")
    source.add_argument("--hf-repo", help="Hugging Face repo holding the exported checkpoint")
    parser.add_argument("--hf-revision", help="commit sha of --hf-repo (required for submission)")
    parser.add_argument("--train-config", default="pi05_base_robosynchallenge_full")
    parser.add_argument("--pi0-step", type=int, default=50, help="actions executed per model call")
    parser.add_argument("--flow-steps", type=int, default=None, help="flow-matching steps per chunk (OpenPI default 10)")
    parser.add_argument("--base", type=Path, default=PACKAGED, help="manifest whose task list is reused")
    parser.add_argument("--task-arg", action="append", default=[], metavar="TASK:KEY=VALUE",
                        help="per-task usr_args override, e.g. table_rearrangement:gripper_scale=20 (repeatable)")
    parser.add_argument("--route", action="append", default=[], metavar="TASK=CHECKPOINT",
                        help="route one task to another checkpoint: a local export dir or <org>/<repo>@<revision> (repeatable)")
    parser.add_argument("--note", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    base = json.loads(args.base.read_text())
    spec = {
        "family": "pi05",
        "checkpoint_marker": "params",
        "usr_args": {"train_config_name": args.train_config, "pi0_step": args.pi0_step},
    }
    if args.flow_steps:
        spec["usr_args"]["flow_steps"] = args.flow_steps
    if args.local_dir:
        local_dir = args.local_dir.resolve()
        if not (local_dir / "params").is_dir() or not (local_dir / "assets").is_dir():
            raise SystemExit(f"{local_dir} is not an exported π0.5 checkpoint (needs params/ and assets/)")
        spec.update(hf_repo=None, local_dir=str(local_dir))
        source = str(local_dir)
    else:
        spec.update(hf_repo=args.hf_repo, hf_revision=args.hf_revision)
        source = f"{args.hf_repo}@{args.hf_revision or 'main'}"

    manifest = {
        "schema_version": base.get("schema_version", "robosyn.submission.v1"),
        "generated_at": dt.date.today().isoformat(),
        "note": args.note or f"All tasks -> one multi-task π0.5 checkpoint ({source}).",
        "defaults": base.get("defaults", {}),
        "tasks": {task: json.loads(json.dumps(spec)) for task in base["tasks"]},
    }
    for item in args.route:
        task, _, target = item.partition("=")
        if task not in manifest["tasks"] or not target:
            raise SystemExit(f"bad --route {item!r} (tasks: {', '.join(manifest['tasks'])})")
        entry = manifest["tasks"][task]
        for key in ("hf_repo", "hf_revision", "local_dir"):
            entry.pop(key, None)
        local = Path(target).expanduser()
        if local.is_dir():
            local = local.resolve()
            if not (local / "params").is_dir() or not (local / "assets").is_dir():
                raise SystemExit(f"--route {task}: {local} is not an exported π0.5 checkpoint")
            entry.update(hf_repo=None, local_dir=str(local))
        elif "@" in target and "/" in target.split("@", 1)[0]:
            repo, _, revision = target.partition("@")
            entry.update(hf_repo=repo, hf_revision=revision)
        else:
            raise SystemExit(f"--route {task}: {target!r} is neither an export directory nor <org>/<repo>@<revision>")
        manifest["note"] += f" {task} -> {target}."
    for item in args.task_arg:
        task, _, assignment = item.partition(":")
        key, _, value = assignment.partition("=")
        if task not in manifest["tasks"] or not key or not value:
            raise SystemExit(f"bad --task-arg {item!r} (tasks: {', '.join(manifest['tasks'])})")
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        manifest["tasks"][task]["usr_args"][key] = parsed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(args.out)
    print(f"wrote {args.out}: {len(manifest['tasks'])} tasks -> pi05 {source}")


if __name__ == "__main__":
    main()
