#!/usr/bin/env python3
"""Build the multi-task (all tasks in one model) datasets for π0/π0.5 training.

Merges the official per-task LeRobot v2.1 datasets into one dataset whose
``tasks.jsonl`` carries every language instruction, so a single policy is
trained on all tasks at once (the language prompt selects the task):

* sim:  <root>/RoboSynChallenge/cobotmagic_Sim_<task>              -> <root>/synth/<name>_sim
* real: <root>/RoboSynChallenge/cobotmagic_RealJoint14Legacy_<task> -> <root>/synth/<name>_real_joint14legacy
        plus data/splits/<name>/real_seed<seed>.json that concatenates every
        task's train/validation/public_test split (same schema as
        make_real_split.py, indices remapped through the merge provenance), so
        the mixed-domain trainer keeps the leak-free real split per task.

Usage::

    python scripts/build_multitask_datasets.py --name all10 --tasks all
    python scripts/build_multitask_datasets.py --name all3 --tasks click_bell,drawer_open_place,manipulate_pipette
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import make_real_split  # noqa: E402


def official_tasks(tasks_tsv: Path) -> list[str]:
    tasks = []
    with tasks_tsv.open(newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row or row[0].startswith("#"):
                continue
            if row[2].startswith("RoboSynChallenge/"):
                tasks.append(row[0])
    return tasks


def merge(out: Path, inputs: list[Path], python: str) -> dict:
    cmd = [python, str(PROJECT_ROOT / "scripts" / "merge_v21_datasets.py"), str(out), *map(str, inputs)]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return json.loads((out / "robosyn_merge.json").read_text())


def load_provenance(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "robosyn_merge_provenance.jsonl").read_text().splitlines() if line.strip()]


def build_combined_split(name: str, tasks: list[str], real_out: Path, seed: int, splits_root: Path) -> Path:
    provenance = load_provenance(real_out)
    by_source: dict[tuple[str, int], int] = {(p["source"], p["source_episode_index"]): p["episode_index"] for p in provenance}
    lengths = {p["episode_index"]: p["frames"] for p in provenance}
    groups = {n: [] for n in make_real_split.SPLIT_NAMES}
    per_task = {}
    for task in tasks:
        manifest = splits_root / task / f"real_seed{seed}.json"
        if not manifest.is_file():
            raise SystemExit(f"per-task real split missing: {manifest} (run scripts/prepare_real_data.sh {task})")
        payload = json.loads(manifest.read_text())
        make_real_split.validate_payload(payload)
        source = str((PROJECT_ROOT / "data" / "lerobot_dataset" / "RoboSynChallenge" / f"cobotmagic_RealJoint14Legacy_{task}").resolve())
        per_task[task] = {"manifest": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                          "revision": payload.get("revision")}
        for split_name in make_real_split.SPLIT_NAMES:
            for old in payload["splits"][split_name]["episode_indices"]:
                key = (source, int(old))
                if key not in by_source:
                    raise SystemExit(f"episode {old} of {task} not found in merge provenance ({source})")
                groups[split_name].append(by_source[key])
    groups = {k: sorted(v) for k, v in groups.items()}
    payload = {
        "schema_version": make_real_split.SCHEMA_VERSION,
        "algorithm": "concat-per-task:" + make_real_split.ALGORITHM,
        "task": name,
        "repo_id": f"synth/{name}_real_joint14legacy",
        "revision": hashlib.sha256(json.dumps(per_task, sort_keys=True).encode()).hexdigest()[:40],
        "seed": seed,
        "source_tasks": per_task,
        "policy": {
            "purpose": "public demonstration development split; never an official score",
            "normalization_may_use": ["train"],
            "model_selection_may_use": ["validation"],
            "final_public_audit_may_use": ["public_test"],
        },
        "splits": {n: make_real_split.split_summary(indices, lengths) for n, indices in groups.items()},
    }
    make_real_split.validate_payload(payload, set(lengths))
    out_path = splits_root / name / f"real_seed{seed}.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if existing != payload:
            raise SystemExit(f"existing combined split differs: {out_path}; refusing to overwrite")
        print(f"combined split verified: {out_path}")
    else:
        make_real_split.atomic_write(out_path, payload)
        print(f"combined split written: {out_path}")
    for n in make_real_split.SPLIT_NAMES:
        print(f"  {n}: episodes={payload['splits'][n]['episodes']} frames={payload['splits'][n]['frames']}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="all10")
    parser.add_argument("--tasks", default="all", help="comma-separated official task names or 'all'")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "lerobot_dataset")
    parser.add_argument("--splits-root", type=Path, default=PROJECT_ROOT / "data" / "splits")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--skip-sim", action="store_true")
    parser.add_argument("--skip-real", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    tasks = official_tasks(PROJECT_ROOT / "config" / "tasks.tsv") if args.tasks == "all" else args.tasks.split(",")
    root = args.data_root.resolve()
    summary = {"name": args.name, "tasks": tasks, "seed": args.seed}
    if not args.skip_sim:
        sim_inputs = [root / "RoboSynChallenge" / f"cobotmagic_Sim_{t}" for t in tasks]
        missing = [str(p) for p in sim_inputs if not (p / "meta" / "info.json").is_file()]
        if missing:
            raise SystemExit(f"missing sim datasets: {missing}")
        sim_out = root / "synth" / f"{args.name}_sim"
        summary["sim"] = merge(sim_out, sim_inputs, args.python) if not sim_out.exists() else json.loads((sim_out / "robosyn_merge.json").read_text())
    if not args.skip_real:
        real_inputs = [root / "RoboSynChallenge" / f"cobotmagic_RealJoint14Legacy_{t}" for t in tasks]
        missing = [str(p) for p in real_inputs if not (p / "meta" / "info.json").is_file()]
        if missing:
            raise SystemExit(f"missing real joint14 datasets (run prepare_real_data.sh): {missing}")
        real_out = root / "synth" / f"{args.name}_real_joint14legacy"
        summary["real"] = merge(real_out, real_inputs, args.python) if not real_out.exists() else json.loads((real_out / "robosyn_merge.json").read_text())
        summary["real_split"] = str(build_combined_split(args.name, tasks, real_out, args.seed, args.splits_root.resolve()))
    (root / "synth" / f"{args.name}_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k in ("name", "tasks", "real_split")}, indent=2))
    for key in ("sim", "real"):
        if key in summary:
            print(f"{key}: episodes={summary[key]['total_episodes']} frames={summary[key]['total_frames']} features={summary[key]['features']}")


if __name__ == "__main__":
    main()
