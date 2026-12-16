#!/usr/bin/env python3
"""Generate factorized domain-randomization profiles from official gym configs.

The official ``random`` configuration mixes every randomizer (light, camera,
robot initial pose, visual materials, distractors, ...) behind one switch.  The
project's synthesis stage (see docs/RUNBOOK_2026-09.md, Phase 1 - EmbodiChain
synthesis, Step 2) needs single-factor and leave-one-out variants so that each
factor's contribution to sim-to-real transfer can be measured separately.

For every task this script reads::

    upstream/configs/<task>/clear/gym_config.json
    upstream/configs/<task>/random/gym_config.json

classifies each ``env.events`` entry of the random config into a factor and
writes::

    config/randomization/<task>/<profile>/gym_config.json
    config/randomization/<task>/manifest.json

Profiles:

* ``<factor>_only``   clear events + only that factor's randomizers
* ``no_<factor>``     random events minus that factor (leave-one-out)
* ``full_random``     identical event set to the official random config
* ``<factor>_only_x<scale>`` (optional ``--widen factor=scale``) widened ranges

Only the event set and the LeRobot ``save_path`` differ from the official
random config; robots, sensors, lights and assets are copied verbatim so the
generated data stays comparable with the official 1,000-episode release.
The upstream repository is never modified; profiles are exposed to the official
launcher through the project overlay (``scripts/common.sh:ensure_overlay``).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Ordered rules: the first match wins.  ``name`` is the event key in
# gym_config["env"]["events"], ``event`` the event dictionary.
FACTOR_RULES = (
    ("light", lambda name, event: event.get("func") == "randomize_light"),
    ("camera", lambda name, event: str(event.get("func", "")).startswith("randomize_camera")),
    (
        "robot_init",
        lambda name, event: event.get("func") in {"randomize_robot_eef_pose", "randomize_robot_qpos"},
    ),
    (
        "distractor",
        lambda name, event: "distractor" in str(event.get("func", "")) or "distractor" in name,
    ),
    ("material", lambda name, event: event.get("func") == "randomize_visual_material"),
    (
        "table",
        lambda name, event: event.get("func") in {"randomize_background_pose", "randomize_table_height"}
        or (("table" in name or "height" in name) and event.get("func") != "randomize_visual_material"),
    ),
)
SCENE_UIDS = {"table", "default_plane"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def material_subfactor(event: dict, robot_uid: str | None) -> str:
    uid = str(event.get("params", {}).get("entity_cfg", {}).get("uid", ""))
    if uid in SCENE_UIDS or "wall" in uid or "plane" in uid or "background" in uid:
        return "material_scene"
    if robot_uid and uid == robot_uid:
        return "material_robot"
    return "material_object"


def classify_events(random_cfg: dict, clear_cfg: dict) -> dict:
    robot_uid = random_cfg.get("robot", {}).get("uid")
    clear_events = set(clear_cfg.get("env", {}).get("events", {}).keys())
    factors: dict[str, list[str]] = {}
    core: list[str] = []
    unmatched: list[str] = []
    for name, event in random_cfg["env"]["events"].items():
        if name in clear_events:
            core.append(name)
            continue
        factor = None
        for candidate, rule in FACTOR_RULES:
            if rule(name, event):
                factor = candidate
                break
        if factor is None:
            unmatched.append(name)
            core.append(name)
            continue
        factors.setdefault(factor, []).append(name)
        if factor == "material":
            factors.setdefault(material_subfactor(event, robot_uid), []).append(name)
    return {"factors": factors, "core": core, "unmatched": unmatched, "robot_uid": robot_uid}


def widen_ranges(params: dict, scale: float) -> dict:
    """Scale every ``*_range`` interval around its centre by ``scale``."""

    def widen_pair(low, high):
        if isinstance(low, list) and isinstance(high, list):
            return [widen_pair(a, b)[0] for a, b in zip(low, high)], [widen_pair(a, b)[1] for a, b in zip(low, high)]
        centre = (float(low) + float(high)) / 2.0
        half = (float(high) - float(low)) / 2.0 * scale
        return centre - half, centre + half

    widened = copy.deepcopy(params)
    for key, value in list(widened.items()):
        if key.endswith("_range") and isinstance(value, list) and len(value) == 2:
            low, high = widen_pair(value[0], value[1])
            widened[key] = [low, high]
        elif key.endswith("_ranges") and isinstance(value, list):
            widened[key] = [list(widen_pair(item[0], item[1])) for item in value]
        elif isinstance(value, dict):
            widened[key] = widen_ranges(value, scale)
    return widened


def build_profile(random_cfg: dict, keep_events: list[str], task: str, profile: str,
                  widen: dict[str, float], factor_of_event: dict[str, str]) -> dict:
    cfg = copy.deepcopy(random_cfg)
    events = cfg["env"]["events"]
    ordered = {name: events[name] for name in events if name in keep_events}
    for name, event in ordered.items():
        factor = factor_of_event.get(name)
        scale = widen.get(factor) if factor else None
        if scale and "params" in event:
            event["params"] = widen_ranges(event["params"], scale)
    cfg["env"]["events"] = ordered
    dataset_cfg = cfg["env"].get("dataset", {})
    for functor in dataset_cfg.values():
        params = functor.get("params", {})
        if "save_path" in params:
            params["save_path"] = f"lerobot_dataset/{task}/{profile}"
            extra = params.setdefault("extra", {})
            extra["randomization_profile"] = profile
    return cfg


def git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_widen(items: list[str]) -> dict[str, float]:
    widen = {}
    for item in items:
        if not re.fullmatch(r"[a-z_]+=\d+(\.\d+)?", item):
            raise SystemExit(f"--widen expects factor=scale, got {item!r}")
        factor, scale = item.split("=")
        widen[factor] = float(scale)
    return widen


def generate(task: str, upstream: Path, out_root: Path, widen: dict[str, float],
             episodes: int | None, include_loo: bool) -> dict:
    clear_path = upstream / "configs" / task / "clear" / "gym_config.json"
    random_path = upstream / "configs" / task / "random" / "gym_config.json"
    if not clear_path.is_file() or not random_path.is_file():
        raise SystemExit(f"missing official clear/random gym_config for task {task}")
    clear_cfg = load_json(clear_path)
    random_cfg = load_json(random_path)
    info = classify_events(random_cfg, clear_cfg)
    factor_of_event = {}
    for factor, names in info["factors"].items():
        if factor.startswith("material_"):
            continue
        for name in names:
            factor_of_event[name] = factor
    for sub in ("material_scene", "material_robot", "material_object"):
        for name in info["factors"].get(sub, []):
            factor_of_event.setdefault(name, sub)

    all_random_events = list(random_cfg["env"]["events"].keys())
    profiles: dict[str, dict] = {}

    def add(profile: str, keep: list[str], widen_map: dict[str, float]):
        cfg = build_profile(random_cfg, keep, task, profile, widen_map, factor_of_event)
        if episodes is not None:
            cfg["max_episodes"] = int(episodes)
        profiles[profile] = {"events": [n for n in all_random_events if n in keep], "widen": widen_map, "config": cfg}

    add("full_random", all_random_events, {})
    for factor, names in info["factors"].items():
        add(f"{factor}_only", info["core"] + names, {})
        if include_loo and not factor.startswith("material_"):
            add(f"no_{factor}", [n for n in all_random_events if n not in names], {})
    for factor, scale in widen.items():
        if factor not in info["factors"]:
            raise SystemExit(f"--widen factor {factor!r} not found for task {task}: {sorted(info['factors'])}")
        tag = f"x{scale:g}".replace(".", "p")
        add(f"{factor}_only_{tag}", info["core"] + info["factors"][factor], {factor: scale})
        add(f"full_random_{factor}_{tag}", all_random_events, {factor: scale})

    task_out = out_root / task
    task_out.mkdir(parents=True, exist_ok=True)
    written = {}
    for profile, payload in profiles.items():
        profile_dir = task_out / profile
        profile_dir.mkdir(exist_ok=True)
        text = json.dumps(payload["config"], indent=4, ensure_ascii=False) + "\n"
        (profile_dir / "gym_config.json").write_text(text)
        written[profile] = {
            "events": payload["events"],
            "widen": payload["widen"],
            "gym_config_sha256": sha256_bytes(text.encode()),
            "max_episodes": payload["config"].get("max_episodes"),
        }
    manifest = {
        "schema_version": "robosyn.randomization_profiles.v1",
        "task": task,
        "upstream_commit": git_head(upstream),
        "base_clear_sha256": sha256_bytes(clear_path.read_bytes()),
        "base_random_sha256": sha256_bytes(random_path.read_bytes()),
        "robot_uid": info["robot_uid"],
        "core_events": info["core"],
        "unmatched_random_events_kept_as_core": info["unmatched"],
        "factors": info["factors"],
        "profiles": written,
        "note": (
            "Profiles are local synthesis/stress-test configurations derived from the public "
            "random config; they are not the organisers' hidden evaluation parameters."
        ),
    }
    (task_out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="+", help="official task names, or 'all'")
    parser.add_argument("--upstream", type=Path, default=PROJECT_ROOT / "upstream")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "config" / "randomization")
    parser.add_argument("--episodes", type=int, default=None,
                        help="override max_episodes in every generated profile")
    parser.add_argument("--widen", action="append", default=[], metavar="FACTOR=SCALE",
                        help="also emit widened-range profiles, e.g. --widen light=1.5")
    parser.add_argument("--no-leave-one-out", action="store_true", help="skip no_<factor> profiles")
    args = parser.parse_args()

    widen = parse_widen(args.widen)
    tasks = args.tasks
    if tasks == ["all"]:
        tasks = sorted(p.name for p in (args.upstream / "configs").iterdir()
                       if (p / "random" / "gym_config.json").is_file() and p.name != "other_tasks")
    for task in tasks:
        manifest = generate(task, args.upstream.resolve(), args.out.resolve(), widen, args.episodes,
                            not args.no_leave_one_out)
        factors = {k: len(v) for k, v in manifest["factors"].items()}
        print(f"{task}: {len(manifest['profiles'])} profiles, factors={factors}, "
              f"core={len(manifest['core_events'])}, unmatched={manifest['unmatched_random_events_kept_as_core']}")


if __name__ == "__main__":
    main()
