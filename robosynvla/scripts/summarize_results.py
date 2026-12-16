#!/usr/bin/env python3
"""Create a conservative CSV inventory from RoboSynChallenge evaluation outputs.

The upstream result schema may evolve. This script never invents a success rate:
it records scalar values only when a JSON key explicitly names success/reward/time.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


KEYS = (
    "success_rate",
    "success",
    "episode_success",
    "reward",
    "episode_reward",
    "inference_time",
    "mean_inference_time",
    "steps",
    "episode_steps",
)


def scalars(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else key
            yield from scalars(item, name)
    elif isinstance(value, (int, float, bool)):
        leaf = prefix.rsplit(".", 1)[-1].lower()
        if leaf in KEYS or any(token in leaf for token in ("success", "inference_time")):
            yield prefix, value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/generated/result_inventory.csv"))
    args = parser.parse_args()
    rows = []
    for path in sorted(args.result_root.rglob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        found = list(scalars(payload))
        if not found:
            rows.append((str(path), "", ""))
        else:
            rows.extend((str(path), key, value) for key, value in found)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("source_json", "metric_key", "value"))
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
