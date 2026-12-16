#!/usr/bin/env python3
"""Create and close one DexSim environment without reset or policy rollout."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--task", default="click_bell")
    parser.add_argument("--setting", choices=("clear", "random"), default="clear")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    project = args.project_root.expanduser().resolve()
    upstream = project / "upstream"
    for path in (project / "compat", upstream, upstream / "policy", project / "EmbodiChain"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    os.chdir(upstream)

    module_path = upstream / "scripts" / "eval_policy.py"
    spec = importlib.util.spec_from_file_location("robosyn_eval_policy", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {module_path}")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    config = {
        "task_name": args.task,
        "setting": args.setting,
        "num_envs": 1,
        "device": "cpu",  # official deploy configs keep env tensors on CPU; DexSim uses gpu_id
        "headless": True,
        "renderer": "hybrid",
        "gpu_id": args.gpu,
        "filter_dataset_saving": True,
    }
    gym_config = evaluator.find_gym_config(config)
    action_config = evaluator.find_action_config(config)
    env, resolved = evaluator.make_env_from_configs(config, gym_config, action_config)
    try:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "task": args.task,
                    "setting": args.setting,
                    "gpu": args.gpu,
                    "env_id": resolved.get("id"),
                    "note": "environment created and closed; no reset and no episode rollout",
                },
                indent=2,
            )
        )
    finally:
        env.close()
        # env.close() defers native teardown when EMBODICHAIN_SIM_EXIT_PROCESS=0;
        # run it here and skip interpreter finalization, whose destructor order
        # (dexsim / Warp / CUDA / renderer) is unsafe and segfaults at exit.
        try:
            from embodichain.lab.sim.sim_manager import SimulationManager

            SimulationManager.flush_cleanup_queue()
        except Exception as exc:  # pragma: no cover - best effort
            print(f"cleanup queue flush failed: {exc}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
