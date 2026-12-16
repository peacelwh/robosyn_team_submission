#!/usr/bin/env python3
"""Materialise the project overlay used by the official launcher/evaluator.

Called by scripts/common.sh:ensure_overlay.  The overlay mirrors the upstream
checkout with symlinks and adds:

* configs/<task>/<clear|random>/gym_config.json  - real copies whose LeRobot
  ``save_path`` is rewritten to an ABSOLUTE path below data/synth/<task>
  (EmbodiChain resolves relative save paths against the upstream tree, which
  would silently drop synthesized data into upstream/lerobot_dataset/);
* configs/<task>/<profile>/gym_config.json       - project randomization
  profiles from config/randomization with absolute save paths;
* policy/                                         - namespace-package directory
  with the official adapters plus submission/policy/robosyn_team.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def link(target: Path, path: Path) -> None:
    if path.is_symlink() or path.exists():
        if path.is_symlink() and os.readlink(path) == str(target):
            return
        if path.is_dir() and not path.is_symlink():
            return  # real directories are managed explicitly below
        path.unlink()
    path.symlink_to(target)


def rewrite_gym_config(src: Path, dst: Path, save_root: Path, profile: str) -> None:
    cfg = json.loads(src.read_text())
    dataset = cfg.get("env", {}).get("dataset", {})
    for functor in dataset.values():
        params = functor.get("params", {})
        if "save_path" in params:
            params["save_path"] = str(save_root)
            params.setdefault("extra", {})["randomization_profile"] = profile
    text = json.dumps(cfg, indent=4, ensure_ascii=False) + "\n"
    if not dst.exists() or dst.read_text() != text:
        dst.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--synth-root", type=Path, required=True)
    parser.add_argument("--eval-result-root", type=Path, required=True)
    args = parser.parse_args()
    project, upstream, overlay = args.project_root.resolve(), args.upstream.resolve(), args.overlay.resolve()
    synth, eval_root = args.synth_root.resolve(), args.eval_result_root.resolve()
    overlay.mkdir(parents=True, exist_ok=True)
    synth.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)

    skip = {"configs", "lerobot_dataset", "eval_result", "policy", ".git", ".venv", ".github"}
    for entry in sorted(upstream.iterdir()):
        if entry.name in skip:
            continue
        link(entry, overlay / entry.name)
    link(synth, overlay / "lerobot_dataset")
    link(eval_root, overlay / "eval_result")

    # policy namespace directory
    policy_dir = overlay / "policy"
    if policy_dir.is_symlink():
        policy_dir.unlink()
    policy_dir.mkdir(exist_ok=True)
    for entry in sorted((upstream / "policy").iterdir()):
        link(entry, policy_dir / entry.name)
    submission = project / "submission" / "policy" / "robosyn_team"
    if submission.is_dir():
        link(submission, policy_dir / "robosyn_team")

    # configs
    configs = overlay / "configs"
    configs.mkdir(exist_ok=True)
    profiles_root = project / "config" / "randomization"
    for task_dir in sorted((upstream / "configs").iterdir()):
        if not task_dir.is_dir():
            continue
        task = task_dir.name
        task_out = configs / task
        task_out.mkdir(exist_ok=True)
        for item in sorted(task_dir.iterdir()):
            if item.is_dir() and (item / "gym_config.json").is_file():
                setting_out = task_out / item.name
                if setting_out.is_symlink():
                    setting_out.unlink()
                setting_out.mkdir(exist_ok=True)
                rewrite_gym_config(item / "gym_config.json", setting_out / "gym_config.json", synth / task, item.name)
                for extra in item.iterdir():
                    if extra.name != "gym_config.json":
                        link(extra, setting_out / extra.name)
            else:
                link(item, task_out / item.name)
        task_profiles = profiles_root / task
        if task_profiles.is_dir():
            for profile in sorted(task_profiles.iterdir()):
                if not (profile / "gym_config.json").is_file():
                    continue
                profile_out = task_out / profile.name
                if profile_out.is_symlink():
                    profile_out.unlink()
                profile_out.mkdir(exist_ok=True)
                rewrite_gym_config(profile / "gym_config.json", profile_out / "gym_config.json", synth / task / profile.name, profile.name)
        # prune settings whose source disappeared
        for existing in task_out.iterdir():
            if existing.is_dir() and not existing.is_symlink() and existing.name not in {"clear", "random"} \
               and not (task_profiles / existing.name / "gym_config.json").is_file() \
               and not (task_dir / existing.name / "gym_config.json").is_file():
                for child in existing.iterdir():
                    child.unlink()
                existing.rmdir()
    print(f"overlay ready: {overlay}")


if __name__ == "__main__":
    main()
