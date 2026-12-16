#!/usr/bin/env python3
"""Validate and aggregate RoboSynVLA episode JSONL with Wilson intervals."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


SCHEMA_VERSIONS = {"robosyn.episode.v1", "robosyn.episode.v2"}
SCHEMA_VERSION = "robosyn.episode.v2"
ALLOWED_SCOPES = {"local_public_reference", "official_submission"}
GROUP_KEYS = ("evaluation_scope", "task", "policy", "setting", "model")


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("Wilson interval requires at least one observation")
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def validate_record(record: dict, source: str, line_number: int) -> None:
    where = f"{source}:{line_number}"
    required = {
        "schema_version", "evaluation_scope", "run_id", "task", "policy", "setting",
        "model", "run_seed", "episode_index", "episode_seed", "success", "env_steps",
        "max_env_steps", "inference_calls", "mean_policy_eval_seconds",
        "failure_type", "source_log", "source_log_sha256", "upstream_commit",
    }
    missing = sorted(required - record.keys())
    if missing:
        raise ValueError(f"{where}: missing fields {missing}")
    if record["schema_version"] not in SCHEMA_VERSIONS:
        raise ValueError(f"{where}: unsupported schema {record['schema_version']!r}")
    scope = record["evaluation_scope"]
    if scope not in ALLOWED_SCOPES:
        raise ValueError(f"{where}: invalid evaluation scope {scope!r}")
    if scope == "local_public_reference" and not re.fullmatch(r"[A-Za-z0-9._-]+", str(record["setting"])):
        raise ValueError(f"{where}: local scope requires a clear/random/profile setting name")
    if scope == "official_submission":
        if record["setting"] != "hidden_official" or not record.get("official_evidence_id"):
            raise ValueError(
                f"{where}: official scope requires hidden_official and official_evidence_id"
            )
    if type(record["success"]) is not bool:
        raise ValueError(f"{where}: success must be boolean")
    if record["success"] and record["failure_type"] is not None:
        raise ValueError(f"{where}: successful episode cannot have failure_type")
    if not record["success"] and not isinstance(record["failure_type"], str):
        raise ValueError(f"{where}: failed episode requires failure_type")
    for key in ("run_seed", "episode_seed", "episode_index", "env_steps", "max_env_steps", "inference_calls"):
        minimum = 1 if key in {"episode_index", "max_env_steps", "inference_calls"} else 0
        if type(record[key]) is not int or record[key] < minimum:
            raise ValueError(f"{where}: invalid {key}")
    timing = record["mean_policy_eval_seconds"]
    if not isinstance(timing, (int, float)) or not math.isfinite(timing) or timing < 0:
        raise ValueError(f"{where}: invalid mean_policy_eval_seconds")


def read_records(paths: list[Path]) -> list[dict]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.rglob("episodes.jsonl")))
        else:
            files.append(path)
    if not files:
        raise ValueError("no episode JSONL files found")

    records = []
    identities = set()
    for path in files:
        with path.open() as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                validate_record(record, str(path), line_number)
                identity = (record["run_id"], record["episode_index"])
                if identity in identities:
                    raise ValueError(f"duplicate episode identity {identity}")
                identities.add(identity)
                records.append(record)
    if not records:
        raise ValueError("episode files contain no records")
    by_run: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_run[record["run_id"]].append(record)
    invariant_keys = (
        "evaluation_scope", "task", "policy", "setting", "model", "run_seed",
        "source_log_sha256", "upstream_commit",
    )
    for run_id, run_records in by_run.items():
        reference = run_records[0]
        for record in run_records[1:]:
            changed = [key for key in invariant_keys if record.get(key) != reference.get(key)]
            if changed:
                raise ValueError(f"run {run_id!r} changes invariant fields {changed}")
        indices = sorted(record["episode_index"] for record in run_records)
        if indices != list(range(1, len(run_records) + 1)):
            raise ValueError(f"run {run_id!r} has non-contiguous episode indices {indices}")
        announced = reference.get("run_episodes")
        if announced is not None and len(run_records) != int(announced):
            raise ValueError(
                f"run {run_id!r} has {len(run_records)} episode records but announced {announced} "
                "(truncated or partially copied episodes.jsonl)"
            )
    return records


def dedupe_repeated_scenes(group: list[dict]) -> tuple[list[dict], int]:
    """Keep one record per evaluated scene (episode_seed) within a group.

    Episode seeds are a deterministic function of run_seed, so re-running with the
    same seed replays identical scenes; counting them twice would narrow the
    Wilson interval without new information.  For every repeated seed the record
    from the run with the most episodes (then the lexicographically first run_id)
    is kept, which makes the choice deterministic.
    """
    run_sizes: dict[str, int] = Counter(record["run_id"] for record in group)
    chosen: dict[int, dict] = {}
    for record in sorted(group, key=lambda r: (-run_sizes[r["run_id"]], r["run_id"], r["episode_index"])):
        chosen.setdefault(int(record["episode_seed"]), record)
    kept = sorted(chosen.values(), key=lambda r: (r["run_id"], r["episode_index"]))
    return kept, len(group) - len(kept)


def aggregate(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        groups[tuple(record[key] for key in GROUP_KEYS)].append(record)

    rows = []
    for key, raw_group in sorted(groups.items()):
        group, repeats_dropped = dedupe_repeated_scenes(raw_group)
        successes = sum(record["success"] for record in group)
        total = len(group)
        lower, upper = wilson_interval(successes, total)
        successful_steps = [record["env_steps"] for record in group if record["success"]]
        timings = [float(record["mean_policy_eval_seconds"]) for record in group]
        calls = sum(int(record["inference_calls"]) for record in group)
        pooled_latency = (
            sum(int(record["inference_calls"]) * float(record["mean_policy_eval_seconds"]) for record in group) / calls
            if calls else None
        )
        failures = Counter(
            record.get("failure_type") or "unspecified"
            for record in group
            if not record["success"]
        )
        efficiencies = [
            max(0.0, 1.0 - record["env_steps"] / record["max_env_steps"]) for record in group
        ]
        row = dict(zip(GROUP_KEYS, key))
        row.update(
            {
                "official_profile": all(record["setting"] in {"clear", "random"} for record in group),
                "action_steps_mean": statistics.fmean(record["env_steps"] for record in group),
                "action_efficiency_mean": statistics.fmean(efficiencies),
                # FAQ formula without the 5% inference term (needs the organisers' RTX 5090 ACT reference time).
                "score_sr75_eff20": 75.0 * successes / total + 20.0 * statistics.fmean(efficiencies),
                "runs": len({record["run_id"] for record in group}),
                "seeds": len({record["run_seed"] for record in group}),
                "episodes": total,
                "repeated_scenes_dropped": repeats_dropped,
                "successes": successes,
                "success_rate": successes / total,
                "wilson95_low": lower,
                "wilson95_high": upper,
                "successful_steps_mean": (
                    statistics.fmean(successful_steps) if successful_steps else None
                ),
                "successful_steps_median": (
                    statistics.median(successful_steps) if successful_steps else None
                ),
                "inference_calls": calls,
                # The scored statistic: mean over every inference call (call-pooled).
                "average_inference_time_seconds": pooled_latency,
                # Distribution of per-EPISODE mean latency (not per-call percentiles,
                # which cannot be recovered from episode records).
                "episode_mean_latency_median": statistics.median(timings),
                "episode_mean_latency_p95": percentile(timings, 0.95),
                "failure_counts": dict(sorted(failures.items())),
            }
        )
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path, default=Path("reports/generated/episode_summary.csv"))
    parser.add_argument("--json", type=Path, default=Path("reports/generated/episode_summary.json"))
    args = parser.parse_args()
    rows = aggregate(read_records(args.inputs))

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    fields = (*GROUP_KEYS, "official_profile", "runs", "seeds", "episodes", "repeated_scenes_dropped",
              "successes", "success_rate", "wilson95_low", "wilson95_high", "action_steps_mean",
              "action_efficiency_mean", "score_sr75_eff20", "successful_steps_mean",
              "successful_steps_median", "inference_calls", "average_inference_time_seconds",
              "episode_mean_latency_median", "episode_mean_latency_p95", "failure_counts")
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["failure_counts"] = json.dumps(row["failure_counts"], sort_keys=True)
            writer.writerow(csv_row)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    print(f"validated and aggregated {sum(row['episodes'] for row in rows)} episodes into {len(rows)} groups")
    print(f"csv={args.csv}")
    print(f"json={args.json}")


if __name__ == "__main__":
    main()
