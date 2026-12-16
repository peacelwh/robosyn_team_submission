#!/usr/bin/env python3
"""Tasks x models table (success and score) for choosing the submission checkpoint.

    python scripts/leaderboard.py runs/eval --setting random --models pi05_all10_sim_30k pi05_c1_40k
    python scripts/leaderboard.py runs/eval --setting random --prefix pi05_      # every matching label

Cells are ``successes/episodes (score)`` with ``score = 75*SR + 20*action efficiency``
(the FAQ formula without the 5% inference term); repeated scenes are counted once.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_episodes import dedupe_repeated_scenes  # noqa: E402
from compare_models import load, summarize  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--setting", default="random")
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--prefix", default="", help="include every model label starting with this prefix")
    parser.add_argument("--commit", default="", help="only episodes evaluated on this upstream commit (prefix)")
    parser.add_argument("--md", type=Path)
    args = parser.parse_args()

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in load(args.inputs, skip_invalid=True):
        if record["setting"] != args.setting:
            continue
        if args.commit and not str(record.get("upstream_commit", "")).startswith(args.commit):
            continue
        model = record["model"]
        if model in args.models or (args.prefix and model.startswith(args.prefix)):
            groups[(record["task"], model)].append(record)
    models = args.models or sorted({m for _, m in groups})
    models = [m for m in models if any(k[1] == m for k in groups)]
    tasks = sorted({t for t, _ in groups})
    if not models:
        raise SystemExit("no matching episodes")
    stats = {key: summarize(dedupe_repeated_scenes(recs)[0]) for key, recs in groups.items()}
    lines = [f"setting `{args.setting}` · cell = successes/episodes (score)", "",
             "| task | " + " | ".join(f"`{m}`" for m in models) + " |",
             "|---|" + "---:|" * len(models)]
    for task in tasks:
        cells = []
        for m in models:
            s = stats.get((task, m))
            cells.append(f"{s['wins']}/{s['n']} ({s['score']:.1f})" if s else "—")
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    mean_sr, mean_score = [], []
    for m in models:
        rows = [stats[(t, m)] for t in tasks if (t, m) in stats]
        complete = len(rows) == len(tasks)
        mark = "" if complete else f" [{len(rows)}/{len(tasks)} tasks]"
        mean_sr.append(f"{100 * statistics.fmean(r['sr'] for r in rows):.1f}%{mark}")
        mean_score.append(f"**{statistics.fmean(r['score'] for r in rows):.1f}**{mark}")
    lines.append("| **mean SR** | " + " | ".join(mean_sr) + " |")
    lines.append("| **mean score** | " + " | ".join(mean_score) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(text)


if __name__ == "__main__":
    main()
