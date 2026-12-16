#!/usr/bin/env python3
"""Convert an official RoboSynChallenge evaluator run into strict JSONL records.

Since upstream commit f061319 (``feat(eval): record action-step and inference
metrics``) ``scripts/eval_policy.py`` writes ``evaluation_metrics.json`` next to
the videos and prints one status line per episode::

    Episode 3: SUCCESS; action_steps=182/361; inference=0.011870s over 4 calls
    [  3/20] success rate: 2/3 = 66.7%

The JSON file is the authoritative source for success, action steps, episode
seeds and the expert-feasibility filter; the log adds the per-episode inference
statistics.  The parser fails closed when either source is incomplete or
inconsistent, so a partial run can never become a reported score.  Logs from
the pre-metrics evaluator (``Episode N policy eval timing: ...``) are still
accepted for archival runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SCHEMA_VERSION = "robosyn.episode.v2"
LEGACY_SCHEMA_VERSION = "robosyn.episode.v1"
LOCAL_SCOPE = "local_public_reference"
OFFICIAL_SETTINGS = {"clear", "random"}
ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|[@-_])")
HEADER_RE = re.compile(r"Episodes:\s*(\d+)\s*\|\s*Seed:\s*(-?\d+)")
MAX_STEPS_RE = re.compile(r"Max env steps:\s*(\d+)")
# Current evaluator (metrics-enabled).
STATUS_V2_RE = re.compile(
    r"Episode\s+(\d+):\s*(SUCCESS|FAIL);\s*action_steps=(\d+)/(\d+);\s*"
    r"inference=([0-9.eE+-]+)s\s+over\s+(\d+)\s+calls"
)
# Legacy evaluator (stdout only).
TIMING_V1_RE = re.compile(
    r"Episode\s+(\d+)\s+policy eval timing:\s*"
    r"avg=([0-9.eE+-]+)s over\s+(\d+)\s+inference calls,\s*"
    r"env_steps=(\d+)/(\d+)"
)
STATUS_V1_RE = re.compile(r"\[\s*(\d+)/(\d+)\]\s+(SUCCESS|FAIL)\b")
VIDEO_RE = re.compile(r"episode_(\d+)_seed_(\d+)_(success|fail)\.mp4")


def clean_log(raw: str) -> str:
    return ANSI_RE.sub("", raw).replace("\r", "\n")


def _positive_int(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{what} must be a positive integer, got {value!r}")
    return value


def _parse_header(text: str, expected_episodes: int | None) -> tuple[int, int, int]:
    headers = HEADER_RE.findall(text)
    if len(headers) != 1:
        raise ValueError(f"expected exactly one evaluation header, found {len(headers)}")
    announced_episodes, run_seed = map(int, headers[0])
    if announced_episodes <= 0:
        raise ValueError("announced episode count must be positive")
    if run_seed < 0:
        raise ValueError("run seed must be non-negative")
    if expected_episodes is not None and announced_episodes != expected_episodes:
        raise ValueError(
            f"log announces {announced_episodes} episodes; expected {expected_episodes}"
        )
    max_step_values = [int(value) for value in MAX_STEPS_RE.findall(text)]
    if len(max_step_values) != 1:
        raise ValueError(f"expected exactly one max-step declaration, found {len(max_step_values)}")
    return announced_episodes, run_seed, max_step_values[0]


def _episode_stats_from_log(text: str) -> tuple[dict[int, dict], str]:
    """Return {episode_index(1-based): stats} and the detected log format."""
    stats: dict[int, dict] = {}
    for match in STATUS_V2_RE.finditer(text):
        index = int(match.group(1))
        if index in stats:
            raise ValueError(f"duplicate status record for episode {index}")
        avg_time = float(match.group(5))
        if not math.isfinite(avg_time) or avg_time < 0:
            raise ValueError(f"invalid inference timing for episode {index}")
        stats[index] = {
            "success": match.group(2) == "SUCCESS",
            "env_steps": int(match.group(3)),
            "max_env_steps": int(match.group(4)),
            "mean_policy_eval_seconds": avg_time,
            "inference_calls": int(match.group(6)),
        }
    if stats:
        return stats, "metrics_v2"

    timings: dict[int, tuple] = {}
    for match in TIMING_V1_RE.finditer(text):
        index = int(match.group(1))
        if index in timings:
            raise ValueError(f"duplicate timing record for episode {index}")
        timings[index] = (float(match.group(2)), int(match.group(3)), int(match.group(4)), int(match.group(5)))
    statuses: dict[int, bool] = {}
    for match in STATUS_V1_RE.finditer(text):
        index = int(match.group(1))
        if index in statuses:
            raise ValueError(f"duplicate status record for episode {index}")
        statuses[index] = match.group(3) == "SUCCESS"
    for index, (avg_time, calls, env_steps, max_steps) in timings.items():
        if index not in statuses:
            continue
        if not math.isfinite(avg_time) or avg_time < 0:
            raise ValueError(f"invalid inference timing for episode {index}")
        stats[index] = {
            "success": statuses[index],
            "env_steps": env_steps,
            "max_env_steps": max_steps,
            "mean_policy_eval_seconds": avg_time,
            "inference_calls": calls,
        }
    if set(timings) != set(statuses):
        raise ValueError("legacy log has mismatched timing/status records")
    return stats, "legacy_v1"


def _validate_metrics(metrics: dict, announced_episodes: int, run_seed: int, max_steps: int,
                      expected: dict | None = None) -> list[dict]:
    if metrics.get("schema_version") != 1:
        raise ValueError(f"unsupported evaluation_metrics schema {metrics.get('schema_version')!r}")
    config = metrics.get("config", {})
    # The evaluator applies --overrides in order, so a stray "--setting X" in the
    # extra args would silently change what ran while our labels kept the
    # positional value.  Refuse to label a run with anything it did not run.
    for key, value in (expected or {}).items():
        if value is not None and config.get(key) is not None and str(config.get(key)) != str(value):
            raise ValueError(
                f"evaluation_metrics config.{key}={config.get(key)!r} disagrees with the requested {key}={value!r}"
            )
    if int(config.get("episode_count", -1)) != announced_episodes:
        raise ValueError("evaluation_metrics episode_count disagrees with the log header")
    if int(config.get("seed", -1)) != run_seed:
        raise ValueError("evaluation_metrics seed disagrees with the log header")
    if int(config.get("timeout_action_steps", -1)) != max_steps:
        raise ValueError("evaluation_metrics timeout_action_steps disagrees with the log header")
    episodes = metrics.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != announced_episodes:
        raise ValueError(
            f"evaluation_metrics lists {len(episodes) if isinstance(episodes, list) else 'no'} episodes; "
            f"expected {announced_episodes}"
        )
    for position, episode in enumerate(episodes):
        if int(episode.get("episode_index", -1)) != position:
            raise ValueError(f"evaluation_metrics episode order broken at position {position}")
        if type(episode.get("success")) is not bool:
            raise ValueError(f"evaluation_metrics episode {position}: success must be boolean")
        _positive_int(episode.get("action_steps"), f"episode {position} action_steps")
        if int(episode["action_steps"]) > max_steps:
            raise ValueError(f"evaluation_metrics episode {position}: action_steps exceeds max steps")
        if not isinstance(episode.get("seed"), int) or episode["seed"] < 0:
            raise ValueError(f"evaluation_metrics episode {position}: invalid seed")
    summary = metrics.get("summary", {})
    successes = sum(episode["success"] for episode in episodes)
    if int(summary.get("success_count", -1)) != successes:
        raise ValueError("evaluation_metrics summary success_count disagrees with episode records")
    return episodes


def parse_run(
    raw: str,
    *,
    run_id: str,
    task: str,
    policy: str,
    setting: str,
    model: str,
    source_log: str,
    source_sha256: str,
    upstream_commit: str,
    expected_episodes: int | None = None,
    fixed_episode_seed: int | None = None,
    metrics: dict | None = None,
    metrics_source: str | None = None,
    metrics_sha256: str | None = None,
) -> tuple[list[dict], dict]:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", setting):
        raise ValueError("setting contains unsafe characters")
    if setting.startswith(("hidden", "official")):
        raise ValueError(f"setting {setting!r} is reserved for organiser results and cannot be a local reference")
    text = clean_log(raw)
    announced_episodes, run_seed, announced_max_steps = _parse_header(text, expected_episodes)
    log_stats, log_format = _episode_stats_from_log(text)
    expected_indices = set(range(1, announced_episodes + 1))
    if set(log_stats) != expected_indices:
        missing = sorted(expected_indices - set(log_stats))
        extra = sorted(set(log_stats) - expected_indices)
        raise ValueError(f"incomplete or unexpected episode records: missing={missing}, extra={extra}")
    for index, stats in log_stats.items():
        if stats["max_env_steps"] != announced_max_steps:
            raise ValueError(f"episode {index} max steps is {stats['max_env_steps']}, expected {announced_max_steps}")
        if stats["env_steps"] < 0 or stats["inference_calls"] < 0:
            raise ValueError(f"invalid count or step value for episode {index}")
        if log_format == "metrics_v2" and stats["inference_calls"] == 0 and stats["env_steps"] > 0:
            raise ValueError(f"episode {index} executed steps without any inference call")

    metrics_episodes = None
    if metrics is not None:
        metrics_episodes = _validate_metrics(
            metrics, announced_episodes, run_seed, announced_max_steps,
            expected={"task": task, "setting": setting, "policy": policy},
        )
        for index in range(1, announced_episodes + 1):
            record = metrics_episodes[index - 1]
            if record["success"] != log_stats[index]["success"]:
                raise ValueError(f"episode {index}: success differs between log and evaluation_metrics")
            if int(record["action_steps"]) != log_stats[index]["env_steps"]:
                raise ValueError(f"episode {index}: action_steps differ between log and evaluation_metrics")
    elif log_format == "metrics_v2":
        raise ValueError("metrics-enabled evaluator log requires evaluation_metrics.json (--metrics-json)")

    video_seeds = {int(episode) + 1: int(seed) for episode, seed, _status in VIDEO_RE.findall(text)}
    if metrics_episodes is not None:
        episode_seeds = [int(record["seed"]) for record in metrics_episodes]
        seed_schedule = "evaluation_metrics.json (expert-feasibility filtered numpy.RandomState(seed) candidates)"
    elif fixed_episode_seed is None:
        rng = np.random.RandomState(run_seed)
        episode_seeds = [int(rng.randint(0, 2**31 - 1)) for _ in expected_indices]
        seed_schedule = "numpy.RandomState(seed).randint(0, 2**31 - 1)"
    else:
        if fixed_episode_seed < 0:
            raise ValueError("fixed episode seed must be non-negative")
        episode_seeds = [fixed_episode_seed] * announced_episodes
        seed_schedule = "fixed_episode_seed"
    if fixed_episode_seed is not None and any(seed != fixed_episode_seed for seed in episode_seeds):
        raise ValueError("evaluation_metrics seeds disagree with --fixed-episode-seed")

    parsed_at = datetime.now(timezone.utc).isoformat()
    scope = LOCAL_SCOPE
    records: list[dict] = []
    for index in range(1, announced_episodes + 1):
        stats = log_stats[index]
        episode_seed = episode_seeds[index - 1]
        if index in video_seeds and video_seeds[index] != episode_seed:
            raise ValueError(
                f"episode {index} seed {episode_seed} disagrees with video seed {video_seeds[index]}"
            )
        env_steps = stats["env_steps"]
        success = stats["success"]
        metrics_record = metrics_episodes[index - 1] if metrics_episodes is not None else {}
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "evaluation_scope": scope,
                "official_profile": setting in OFFICIAL_SETTINGS,
                "run_id": run_id,
                "task": task,
                "policy": policy,
                "setting": setting,
                "model": model,
                "run_seed": run_seed,
                "episode_index": index,
                "episode_seed": episode_seed,
                "seed_schedule": seed_schedule,
                "candidate_index": metrics_record.get("candidate_index"),
                "expert_plan_steps": metrics_record.get("expert_plan_steps"),
                "run_episodes": announced_episodes,
                "success": success,
                # The official loop ends an unsuccessful episode only at the step
                # limit and reports every failure as max_env_steps
                # (eval_policy.py: effective_steps = env_steps if success else
                # max_env_steps).  "Did not succeed within H steps" is therefore the
                # only failure category the protocol can express.
                "failure_type": None if success else "timeout",
                "env_steps": env_steps,
                "max_env_steps": announced_max_steps,
                "action_efficiency": max(0.0, 1.0 - env_steps / announced_max_steps),
                "inference_calls": stats["inference_calls"],
                "mean_policy_eval_seconds": stats["mean_policy_eval_seconds"],
                "source_log": source_log,
                "source_log_sha256": source_sha256,
                "source_metrics": metrics_source,
                "source_metrics_sha256": metrics_sha256,
                "log_format": log_format,
                "upstream_commit": upstream_commit,
                "parsed_at_utc": parsed_at,
            }
        )

    successes = sum(record["success"] for record in records)
    total_calls = sum(record["inference_calls"] for record in records)
    # Official statistic: np.mean over every individual inference call of the run
    # (eval_policy.py pools all_inference_times).  The log gives per-episode means
    # and call counts, so the pooled mean is the call-weighted mean of those.
    pooled_latency = (
        sum(record["inference_calls"] * record["mean_policy_eval_seconds"] for record in records) / total_calls
        if total_calls else None
    )
    if metrics is not None and pooled_latency is not None:
        official = (metrics.get("summary") or {}).get("average_inference_time_seconds")
        if official is not None and abs(float(official) - pooled_latency) > max(1e-5, 1e-3 * float(official)):
            raise ValueError(
                f"call-pooled latency {pooled_latency:.6f}s disagrees with evaluator {float(official):.6f}s"
            )
        if official is not None:
            pooled_latency = float(official)
    summary = {
        "schema_version": "robosyn.run.v2",
        "evaluation_scope": scope,
        "official_score": False,
        "official_profile": setting in OFFICIAL_SETTINGS,
        "warning": (
            "clear/random and project profiles are public local reference settings, not the hidden "
            "official competition evaluation"
        ),
        "run_id": run_id,
        "task": task,
        "policy": policy,
        "setting": setting,
        "model": model,
        "run_seed": run_seed,
        "episodes": announced_episodes,
        "successes": successes,
        "success_rate": successes / announced_episodes,
        "max_env_steps": announced_max_steps,
        "mean_action_steps": float(np.mean([record["env_steps"] for record in records])),
        "mean_action_efficiency": float(np.mean([record["action_efficiency"] for record in records])),
        "inference_calls": total_calls,
        # Scored statistic (call-pooled); what the 5% inference-efficiency term uses.
        "average_inference_time_seconds": pooled_latency,
        # Unweighted mean of per-episode means - NOT the scored statistic; kept only
        # so older reports can be compared.
        "episode_mean_policy_eval_seconds": float(np.mean([record["mean_policy_eval_seconds"] for record in records])),
        "source_log": source_log,
        "source_log_sha256": source_sha256,
        "source_metrics": metrics_source,
        "source_metrics_sha256": metrics_sha256,
        "log_format": log_format,
        "upstream_commit": upstream_commit,
        "parsed_at_utc": parsed_at,
    }
    if metrics is not None:
        summary["feasibility_filter"] = metrics.get("feasibility_filter")
        summary["platform"] = metrics.get("platform")
        summary["evaluator_summary"] = metrics.get("summary")
    return records, summary


def _atomic_write(path: Path, text: str) -> None:
    """Never leave a partially written record file where aggregators look."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text)
    os.replace(temporary, path)


# Backwards-compatible name used by older tests/tools.
def parse_log(raw: str, **kwargs) -> tuple[list[dict], dict]:
    return parse_run(raw, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--upstream-commit", required=True)
    parser.add_argument("--expected-episodes", type=int)
    parser.add_argument("--fixed-episode-seed", type=int)
    parser.add_argument("--metrics-json", type=Path, help="evaluation_metrics.json written by eval_policy.py")
    args = parser.parse_args()

    raw_bytes = args.log.read_bytes()
    raw = raw_bytes.decode("utf-8", errors="replace")
    metrics = None
    metrics_sha = None
    if args.metrics_json is not None:
        metrics_bytes = args.metrics_json.read_bytes()
        metrics = json.loads(metrics_bytes)
        metrics_sha = hashlib.sha256(metrics_bytes).hexdigest()
    records, summary = parse_run(
        raw,
        run_id=args.run_id,
        task=args.task,
        policy=args.policy,
        setting=args.setting,
        model=args.model,
        source_log=str(args.log),
        source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        upstream_commit=args.upstream_commit,
        expected_episodes=args.expected_episodes,
        fixed_episode_seed=args.fixed_episode_seed,
        metrics=metrics,
        metrics_source=str(args.metrics_json) if args.metrics_json else None,
        metrics_sha256=metrics_sha,
    )
    _atomic_write(args.output, "".join(json.dumps(record, sort_keys=True) + "\n" for record in records))
    _atomic_write(args.summary, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        f"wrote {len(records)} complete local-reference episode records to {args.output} "
        f"(success {summary['successes']}/{summary['episodes']}, format={summary['log_format']})"
    )


if __name__ == "__main__":
    main()
