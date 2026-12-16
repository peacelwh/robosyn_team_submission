#!/usr/bin/env python3
"""Per-task, same-seed comparison of evaluated models (e.g. multi-task π0.5 vs the package baseline).

Models are the ``model`` labels written by eval.sh (``ROBOSYN_EVAL_MODEL_LABEL`` for
submission sweeps).  Episode seeds are a deterministic function of the run seed, so
two models evaluated with the same ``--seed`` face identical scenes; the paired
columns count the scenes only one of them solves, and ``p`` is the exact two-sided
McNemar (binomial) test on those discordant scenes.

    python scripts/compare_models.py runs/eval --models package_2026-09-22 pi05_all10_sim_10k --setting random
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_episodes import dedupe_repeated_scenes, read_records, wilson_interval  # noqa: E402


def mcnemar_exact(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(inputs: list[Path], skip_invalid: bool) -> list[dict]:
    files: list[Path] = []
    for path in inputs:
        files.extend(sorted(path.rglob("episodes.jsonl")) if path.is_dir() else [path])
    records = []
    for path in files:
        try:
            records.extend(read_records([path]))
        except ValueError as exc:
            if not skip_invalid:
                raise
            print(f"skipping {path}: {exc}", file=sys.stderr)
    return records


def summarize(group: list[dict]) -> dict:
    n = len(group)
    wins = sum(bool(r["success"]) for r in group)
    low, high = wilson_interval(wins, n)
    eff = statistics.fmean(max(0.0, 1.0 - r["env_steps"] / r["max_env_steps"]) for r in group)
    return {"n": n, "wins": wins, "sr": wins / n, "low": low, "high": high,
            "score": 75.0 * wins / n + 20.0 * eff,
            "by_seed": {int(r["episode_seed"]): bool(r["success"]) for r in group}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--models", nargs=2, required=True, metavar=("A", "B"))
    parser.add_argument("--setting", default="random")
    parser.add_argument("--skip-invalid", action="store_true", help="skip unreadable/truncated runs instead of failing")
    parser.add_argument("--md", type=Path, help="also write the markdown table here")
    args = parser.parse_args()
    model_a, model_b = args.models

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in load(args.inputs, args.skip_invalid):
        if record["setting"] == args.setting and record["model"] in (model_a, model_b):
            groups[(record["task"], record["model"])].append(record)
    tasks = sorted({task for task, _ in groups})
    if not tasks:
        raise SystemExit(f"no episodes for models {model_a}/{model_b} in setting {args.setting!r}")

    lines = [
        f"setting `{args.setting}` · A = `{model_a}` · B = `{model_b}` · score = 75·SR + 20·action efficiency",
        "",
        "| task | A SR | A Wilson 95% | A score | B SR | B Wilson 95% | B score | paired scenes | only A | only B | McNemar p |",
        "|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    both_scores: dict[str, list[float]] = {model_a: [], model_b: []}
    both_srs: dict[str, list[float]] = {model_a: [], model_b: []}
    for task in tasks:
        cells, stats = [], {}
        for model in (model_a, model_b):
            group = groups.get((task, model))
            if not group:
                cells += ["—", "—", "—"]
                continue
            stats[model] = summarize(dedupe_repeated_scenes(group)[0])
            s = stats[model]
            cells += [f"{s['wins']}/{s['n']}", f"[{100 * s['low']:.0f}%, {100 * s['high']:.0f}%]", f"{s['score']:.1f}"]
        if len(stats) == 2:
            a, b = stats[model_a]["by_seed"], stats[model_b]["by_seed"]
            common = sorted(set(a) & set(b))
            only_a = sum(a[s] and not b[s] for s in common)
            only_b = sum(b[s] and not a[s] for s in common)
            cells += [str(len(common)), str(only_a), str(only_b), f"{mcnemar_exact(only_a, only_b):.3f}"]
            for model in (model_a, model_b):
                both_scores[model].append(stats[model]["score"])
                both_srs[model].append(stats[model]["sr"])
        else:
            cells += ["—"] * 4
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    if both_scores[model_a]:
        k = len(both_scores[model_a])
        lines.append(
            f"| **mean over {k} tasks with both** | {100 * statistics.fmean(both_srs[model_a]):.1f}% | | "
            f"**{statistics.fmean(both_scores[model_a]):.1f}** | {100 * statistics.fmean(both_srs[model_b]):.1f}% | | "
            f"**{statistics.fmean(both_scores[model_b]):.1f}** | | | | |"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(text)


if __name__ == "__main__":
    main()
