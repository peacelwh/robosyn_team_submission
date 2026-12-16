#!/usr/bin/env python3
"""Collect item_assembly demonstrations with the closed-loop corrective expert (relative docking, ia_diag.py).

The environment, the recorder (LeRobotRecorder from the task's gym_config) and the saving rule (an episode is
written at the next reset only if it succeeded) are exactly the official collection pipeline (scripts/run_env.py);
only the action source changes: the scripted expert plan until --switch, then the right arm docks relative to the
true pose of the left-hand part.  Scenes come from the evaluator's seed stream (prepare_episode_reset + reset(seed)).

  cd <collection overlay>; python collect_corrective.py --gym_config cfg.json --action_config act.json \
      --num_envs 1 --gpu_id G --target 100 --scene_seed 1000 --switch 230 --log out.jsonl
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import gymnasium as gym

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robosynchallenge  # noqa: F401,E402  (registers tasks)
import embodichain.lab.gym.utils.gym_utils as gym_utils  # noqa: E402
from embodichain.lab.gym.utils.gym_utils import add_env_launcher_args_to_parser, build_env_cfg_from_args  # noqa: E402

gym_utils.DEFAULT_MANAGER_MODULES = gym_utils.DEFAULT_MANAGER_MODULES + [
    "robosynchallenge.managers.actions", "robosynchallenge.managers.datasets",
    "robosynchallenge.managers.events", "robosynchallenge.managers.observations",
]
import ia_diag as D  # noqa: E402  (relative_docking, StepHook, prepare_episode_reset via eval_policy)


def saved_count(env):
    try:
        dm = env.get_wrapper_attr("dataset_manager")
    except AttributeError:
        dm = getattr(getattr(env, "unwrapped", env), "dataset_manager", None)
    counts = [int(f.func.curr_episode) for cfgs in getattr(dm, "_mode_functor_cfgs", {}).values()
              for f in cfgs if hasattr(getattr(f, "func", None), "curr_episode")]
    return max(counts) if counts else None


def main():
    parser = argparse.ArgumentParser()
    add_env_launcher_args_to_parser(parser)
    parser.add_argument("--target", type=int, default=50, help="successful episodes to save")
    parser.add_argument("--max_attempts", type=int, default=400)
    parser.add_argument("--scene_seed", type=int, default=1000, help="seed of the scene-seed stream")
    parser.add_argument("--switch", type=int, default=230)
    parser.add_argument("--strategy", choices=["relative", "expert"], default="relative")
    parser.add_argument("--max_steps", type=int, default=480, help="stop before the env's own truncation")
    parser.add_argument("--log", required=True)
    args = parser.parse_args()

    env_cfg, gym_config, action_config = build_env_cfg_from_args(args)
    env = gym.make(id=gym_config["id"], cfg=env_cfg, **action_config)
    rng = np.random.RandomState(args.scene_seed)
    log = open(args.log, "a")
    try:
        env.reset(options={"save_data": False})
        start = saved_count(env) or 0
        attempts = 0
        while (saved_count(env) or 0) - start < args.target and attempts < args.max_attempts:
            attempts += 1
            ep_seed = int(rng.randint(0, 2**31 - 1))
            ep_seed = D.EP.prepare_episode_reset(env, ep_seed)
            env.reset(seed=ep_seed, options={"save_data": False})      # drop anything unsaved, set the scene
            with D.EP.suppress_expert_output():
                actions = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
            if actions is None or len(actions) == 0:
                log.write(json.dumps({"seed": ep_seed, "status": "no_plan"}) + "\n"); log.flush()
                continue
            hook = D.StepHook(env, probe=10**9)
            t0 = time.time()
            if args.strategy == "relative":
                info = D.relative_docking(env, hook, actions, args.max_steps, t_switch=args.switch)
            else:
                info, t = {"success": False}, 0
                while hook.steps < args.max_steps:
                    hook.step(actions[min(t, len(actions) - 1)]); t += 1
                    if env.get_wrapper_attr("is_task_success")():
                        info["success"] = True
                        break
            before = saved_count(env) or 0
            env.reset(options={"save_data": True})                    # the recorder keeps it only if it succeeded
            after = saved_count(env) or 0
            rec = {"seed": ep_seed, "strategy": args.strategy, "switch": args.switch, "success": bool(info.get("success")),
                   "saved": after > before, "steps": int(hook.steps), "saved_total": after - start,
                   "info": {k: v for k, v in info.items() if k != "success"}, "wall_s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"[collect_corrective] attempt {attempts} seed {ep_seed} success={rec['success']} saved={rec['saved']} total={rec['saved_total']}", flush=True)
        print(f"COLLECT_CORRECTIVE_DONE saved={(saved_count(env) or 0) - start} attempts={attempts}", flush=True)
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"close failed: {exc}")
        try:
            from embodichain.lab.sim.sim_manager import SimulationManager
            SimulationManager.flush_cleanup_queue()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
