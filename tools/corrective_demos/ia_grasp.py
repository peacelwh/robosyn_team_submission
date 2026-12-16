#!/usr/bin/env python3
"""Diagnostics for the v5 corrective expert: the in-hand pose each part *should* have under the scripted plan
(rel_nom = inv(FK(plan at gripper close)) @ T_part at reset) versus the in-hand pose the expert actually gets
(probe after the lift).  Collection env, evaluator seed stream + feasibility filter, expert executed open loop.

  cd <collection overlay>; python ia_grasp.py --episodes 10 --seed 0 --gpu G --out x.jsonl
"""
import argparse, json, os, sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ia_diag as D  # noqa: E402

EP = D.EP
ARMS = (("right_arm", "guijiao1"), ("left_arm", "guijiao2"))


def control_parts(env):
    """Action-vector indices of each named control part (arms and grippers)."""
    u = env.unwrapped
    active = list(u.active_joint_ids)
    out = {}
    for name in ("left_arm", "right_arm", "left_eef", "right_eef", "left_gripper", "right_gripper", "left_hand", "right_hand"):
        try:
            ids = u.robot.get_joint_ids(name=name, remove_mimic=True)
        except Exception:  # noqa: BLE001
            continue
        idx = [active.index(j) for j in ids if j in active]
        if idx:
            out[name] = idx
    return out


def close_step(plan, dim, start=20):
    v = np.array([float(torch.as_tensor(a).reshape(-1)[dim]) for a in plan])
    if np.ptp(v) < 1e-4:
        return None
    thr = (v.max() + v.min()) / 2
    first = v[start]
    for t in range(start, len(v)):
        if (v[t] > thr) != (first > thr):
            return t
    return None


def rel_err(Ra, Rb):
    d = np.linalg.inv(Ra) @ Rb
    ang = float(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))))
    return round(float(np.linalg.norm(d[:3, 3])) * 1000, 1), round(ang, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--probe", type=int, default=150)
    ap.add_argument("--config", default="/scratch/rt/RoboSynChallenge/policy/robosyn_team/deploy_policy.yml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    config = yaml.safe_load(open(args.config))
    config.update(task_name="item_assembly", setting="random", seed=args.seed, gpu_id=args.gpu, headless=True,
                  eval_video_log=False)
    gym_cfg = EP.find_gym_config(config)
    env, gym_cfg = EP.make_env_from_configs(config, gym_cfg, EP.find_action_config(config))
    sync = int(config.get("eval_reset_sync_steps", 0))
    base = EP.RecordingEnvProxy(env, None, reset_sync_steps=sync) if sync > 0 else env
    hook = D.StepHook(base, probe=args.probe)
    parts = control_parts(env)
    print("[ia_grasp] control parts:", parts, "action dim", int(np.prod(env.unwrapped.single_action_space.shape)), flush=True)
    rng = np.random.RandomState(args.seed)
    out = open(args.out, "a")
    done = 0
    while done < args.episodes:
        ep_seed = int(rng.randint(0, 2**31 - 1))
        with EP.suppress_expert_output():
            feas = EP.check_episode_feasibility(base, seed=ep_seed)
        if not feas["feasible"]:
            continue
        ep_seed = EP.prepare_episode_reset(base, ep_seed)
        hook.reset(seed=ep_seed, options={"save_data": False})
        with EP.suppress_expert_output():
            plan = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
        snap0 = D.snapshot(env)
        robot = env.unwrapped.robot
        rec = {"seed": ep_seed, "plan_len": len(plan)}
        grip = {k: v for k, v in parts.items() if not k.endswith("_arm")}
        for arm, part in ARMS:
            side = arm.split("_")[0]
            gdims = [d for k, v in grip.items() if k.startswith(side) for d in v]
            g = close_step(plan, gdims[0]) if gdims else None
            aidx = parts[arm]
            q = torch.as_tensor(plan[g if g is not None else 70]).reshape(-1)[aidx][None].float()
            T_ee = D.mat(robot.compute_fk(qpos=q, name=arm, to_matrix=True))
            rel_nom = np.linalg.inv(T_ee) @ np.array(snap0[part]["T_obj"])
            rec[part] = {"close_step": g, "gripper_dims": gdims, "rel_nom": rel_nom.tolist()}
        t, success = 0, False
        while hook.steps < 480:
            hook.step(plan[min(t, len(plan) - 1)]); t += 1
            if env.get_wrapper_attr("is_task_success")():
                success = True
                break
        rec["success"], rec["steps"] = success, hook.steps
        if hook.probe_snap is not None:
            for arm, part in ARMS:
                rel_act = np.array(hook.probe_snap[part]["rel"])
                rec[part]["rel_probe"] = rel_act.tolist()
                rec[part]["err_mm_deg"] = rel_err(np.array(rec[part]["rel_nom"]), rel_act)
        out.write(json.dumps(rec) + "\n"); out.flush()
        done += 1
        print(f"[ia_grasp] {done} seed {ep_seed} success={success} steps={hook.steps} close="
              f"{rec['guijiao1']['close_step']}/{rec['guijiao2']['close_step']} err g1={rec['guijiao1'].get('err_mm_deg')} "
              f"g2={rec['guijiao2'].get('err_mm_deg')}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
