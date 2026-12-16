"""Scripted-expert adapter for RoboSynChallenge scripts/eval_policy.py (2026-10-30).

get_model / eval / reset_model as required by the evaluator.  On the first eval() call of an episode the task
expert is planned on the evaluator's reset scene (exactly what scripts/run_env.py does for collection); the plan is
then executed one action per env.step, holding the last action once the plan is exhausted so the task's 55-step
stability check can trigger.  Environment variables:
  ROBOSYN_EXPERT_EXPORT=<json>   append every episode's actions ({"<episode position>": [[14 floats], ...]}) plus
                                 plan metadata; usable as ROBOSYN_OPENLOOP_ACTIONS for the open-loop replay patch.
"""
import json, os, time
import numpy as np
import torch

_STATE = {"export": None}


def _export_path():
    return os.environ.get("ROBOSYN_EXPERT_EXPORT") or None


def get_model(usr_args):
    model = {"plan": None, "step": 0, "episode": -1, "plan_steps": [], "plan_failed": []}
    path = _export_path()
    if path:
        _STATE["export"] = {"actions": {}, "meta": {}}
        print(f"[expert_hb] exporting per-episode actions to {path}", flush=True)
    return model


def reset_model(model):
    model["plan"] = None
    model["step"] = 0
    model["episode"] += 1


def _plan(env, model):
    unwrapped = env.unwrapped if hasattr(env, "unwrapped") else env
    t0 = time.perf_counter()
    action_list = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
    dt = time.perf_counter() - t0
    if action_list is None or len(action_list) == 0:
        print(f"[expert_hb] episode {model['episode']}: expert planning FAILED ({dt:.1f}s)", flush=True)
        model["plan_failed"].append(model["episode"])
        plan = None
    else:
        plan = torch.as_tensor(action_list)  # (T, num_envs, 14)
        print(f"[expert_hb] episode {model['episode']}: planned {len(plan)} steps in {dt:.1f}s", flush=True)
    model["plan"] = plan
    model["plan_steps"].append(0 if plan is None else int(len(plan)))
    path = _export_path()
    if path:
        key = str(model["episode"])
        _STATE["export"]["actions"][key] = [] if plan is None else [row.reshape(-1).tolist() for row in plan]
        _STATE["export"]["meta"][key] = {"plan_steps": model["plan_steps"][-1],
                                         "seed": int(getattr(unwrapped, "_robosyn_episode_seed", -1))}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_STATE["export"]["actions"], f)
        os.replace(tmp, path)
        with open(path + ".meta.json", "w") as f:
            json.dump(_STATE["export"]["meta"], f, indent=1)


def _current_qpos_action(env):
    """Absolute target = current qpos of the 14 active joints (same indexing as the expert action list)."""
    unwrapped = env.unwrapped
    qpos = unwrapped.robot.get_qpos()
    if isinstance(qpos, torch.Tensor):
        qpos = qpos.detach().cpu()
    qpos = torch.as_tensor(np.asarray(qpos), dtype=torch.float32).reshape(1, -1)
    ids = list(getattr(unwrapped, "active_joint_ids", range(qpos.shape[1])))
    return qpos[:, ids]


def _object_xyz(env, name):
    try:
        pose = env.unwrapped.sim.get_rigid_object(name).get_local_pose(to_matrix=True)
        pose = pose.detach().cpu().numpy() if isinstance(pose, torch.Tensor) else np.asarray(pose)
        return [round(float(v), 5) for v in pose[0, :3, 3]]
    except Exception as exc:  # never let logging break the rollout
        return [float("nan")] * 3


def _log_state(env, model):
    path = _export_path()
    if not path:
        return
    key = str(model["episode"])
    rec = _STATE["export"].setdefault("states", {}).setdefault(key, {"basket": [], "milk": []})
    rec["basket"].append(_object_xyz(env, "basket")); rec["milk"].append(_object_xyz(env, "milk"))
    if model["step"] % 50 == 0 or (model["plan"] is not None and model["step"] >= len(model["plan"])):
        with open(path + ".states.json", "w") as f:
            json.dump(_STATE["export"]["states"], f)


def eval(env, model, obs):
    if model["plan"] is None and model["step"] == 0:
        _plan(env, model)
    plan = model["plan"]
    if plan is None:
        action = _current_qpos_action(env)  # planning failed: stand still until timeout
    else:
        action = plan[min(model["step"], len(plan) - 1)]
    model["step"] += 1
    t0 = time.perf_counter()
    obs, reward, terminated, truncated, info = env.step(action)
    _log_state(env, model)
    return obs, info, truncated, [0.0]
