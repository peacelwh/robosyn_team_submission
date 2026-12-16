#!/usr/bin/env python3
"""Type-B corrective demonstrations for item_assembly (DAgger / expert-intervention style).

The submission policy (policy/robosyn_team, F7) runs each scene exactly like the evaluator.  Once both parts are
lifted (the policy has grasped them), after a random delay, the closed-loop expert takes over from the policy's own
state: the expert phase is the plan step whose two-arm joint configuration is closest to the current one, both arms
rejoin the scripted plan from there (rate-limited from the policy's last command, so there is no jump), the grippers
hold the policy's last command, and from plan step 230 on the right arm docks guijiao1 relative to the *actual*
guijiao2 (ia_diag.relative_docking, the v4 expert used for the type-A demos).  Since 10-16 the default takeover
expert is v7 (--expert v7): the same resumption with grasp compensation (ia_diag.compensated_plan; large right-hand
tilts shared between both hands), 69% vs v4 54% from the expert's own states on 85 paired scenes.  The episode (policy prefix + expert
takeover) is written by the task's own LeRobotRecorder only if the takeover succeeds; scenes the policy solves on
its own are logged but not saved (unless --save_policy_success).

The policy runs in its own venv behind policy_server.py (one inference cycle of pi05_runtime.eval per request; the
chunk is executed open loop here, exactly like the evaluator); this process runs the simulator in the collection env
(LeRobot 0.4 for the official recorder), from the collection overlay root:
  python collect_dagger.py --sock s.sock --gym_config cfg.json --gpu G --target 80 --scene_seed 5000 --log out.jsonl
"""
import argparse, io, json, os, sys, time
from multiprocessing.connection import Client

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ia_diag as D  # noqa: E402  (eval_policy helpers as D.EP, snapshot, relative_docking, StepHook)

EP = D.EP


CAMS = ("cam_high", "cam_right_wrist", "cam_left_wrist")


def _np(x):
    x = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return x


class PolicyClient:
    """Talks to policy_server.py (npz byte messages)."""

    def __init__(self, sock, timeout=900):
        t0 = time.time()
        while True:
            try:
                self.conn = Client(sock, family="AF_UNIX")
                return
            except (FileNotFoundError, ConnectionRefusedError):
                if time.time() - t0 > timeout:
                    raise
                time.sleep(5)

    def _call(self, **arrays):
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        self.conn.send_bytes(buf.getvalue())
        z = np.load(io.BytesIO(self.conn.recv_bytes()), allow_pickle=False)
        return {k: z[k] for k in z.files}

    def reset(self):
        self._call(cmd=np.array("reset"))

    def act(self, obs, instruction):
        req = {"cmd": np.array("act"), "instruction": np.array(instruction or "")}
        for n in CAMS:
            f = _np(obs["sensor"][n]["color"])
            req[n] = f[0] if f.ndim == 4 else f
        q = _np(obs["robot"]["qpos"])
        req["qpos"] = (q[0] if q.ndim > 1 else q).astype(np.float32)
        return self._call(**req)["actions"]


def format_action(action, env):
    """pi05_runtime.format_action."""
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    env_dim = int(np.prod(env.unwrapped.single_action_space.shape))
    return torch.as_tensor(action[:env_dim], dtype=torch.float32, device=env.unwrapped.device).unsqueeze(0)


def lifted(env, z0, dz):
    snap = D.snapshot(env)
    return all(snap[p]["T_obj"][2][3] - z0[p] > dz for p in ("guijiao1", "guijiao2"))


def saved_count(env):
    try:
        dm = env.get_wrapper_attr("dataset_manager")
    except AttributeError:
        dm = getattr(getattr(env, "unwrapped", env), "dataset_manager", None)
    counts = [int(f.func.curr_episode) for cfgs in getattr(dm, "_mode_functor_cfgs", {}).values()
              for f in cfgs if hasattr(getattr(f, "func", None), "curr_episode")]
    return max(counts) if counts else None


def takeover_plan(env, plan, last_action, lo, hi, max_dq):
    """Synthetic action list that resumes the closed-loop expert (v4) from the policy's state: the plan step p whose
    two-arm joint configuration is closest to the current one (searched in [lo, hi]) is taken as the expert phase;
    from there both arms move along the scripted plan with |dq| <= max_dq per step (starting from the policy's last
    command, so there is no jump), the grippers hold the policy's last command.  relative_docking then servos the right
    arm from plan step 230 on, exactly as in v4.  Returns (actions from phase p on, p, joint distance at p)."""
    u = env.unwrapped
    active = list(u.active_joint_ids)
    idx = [active.index(j) for arm in ("left_arm", "right_arm") for j in u.robot.get_joint_ids(name=arm, remove_mimic=True)]
    hold = torch.as_tensor(last_action).clone()
    P = np.stack([torch.as_tensor(plan[i]).reshape(-1)[idx].cpu().numpy() for i in range(len(plan))]).astype(np.float64)
    q = np.concatenate([u.robot.get_qpos(name=arm).reshape(-1).cpu().numpy() for arm in ("left_arm", "right_arm")]).astype(np.float64)
    hi = min(hi, len(plan) - 1)
    phase = lo + int(np.argmin(np.linalg.norm(P[lo:hi + 1] - q, axis=1)))
    q_cmd = hold.reshape(-1)[idx].cpu().numpy().astype(np.float64)
    out = []
    for i in range(phase, len(plan)):
        q_cmd = q_cmd + np.clip(P[i] - q_cmd, -max_dq, max_dq)
        a = hold.clone()
        a.reshape(-1)[idx] = torch.as_tensor(q_cmd, dtype=a.dtype)
        out.append(a)
    return out, phase, float(np.linalg.norm(P[phase] - q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True, help="policy_server.py socket")
    ap.add_argument("--gym_config", required=True, help="item_assembly random gym_config with this worker's save_path")
    ap.add_argument("--config", default="/scratch/rt/RoboSynChallenge/policy/robosyn_team/deploy_policy.yml",
                    help="evaluator deploy config (env settings: renderer, reset sync, max steps)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--target", type=int, default=80, help="successful takeover episodes to save")
    ap.add_argument("--max_attempts", type=int, default=600)
    ap.add_argument("--scene_seed", type=int, default=5000)
    ap.add_argument("--lift_dz", type=float, default=0.03)
    ap.add_argument("--delay_min", type=int, default=0)
    ap.add_argument("--delay_max", type=int, default=60)
    ap.add_argument("--t_abort", type=int, default=330, help="no takeover by this step -> give up on the scene")
    ap.add_argument("--plan_lo", type=int, default=79, help="plan phase search window (lift/move .. end of splice)")
    ap.add_argument("--plan_hi", type=int, default=266)
    ap.add_argument("--max_dq", type=float, default=0.02, help="joint rate limit while rejoining the plan")
    ap.add_argument("--servo_from", type=int, default=230, help="plan step at which the right arm starts servoing (v4)")
    ap.add_argument("--expert", choices=["v4", "v7"], default="v7", help="takeover expert (v7 = grasp compensation)")
    ap.add_argument("--tilt_gate", type=float, default=10.0, help="v7: right-hand axis tilt (deg) above which it is shared")
    ap.add_argument("--split", type=float, default=0.5, help="v7: share of a large right-hand tilt taken by the left hand")
    ap.add_argument("--max_off", type=float, default=1.2, help="v7: largest per-joint IK correction (rad) accepted")
    ap.add_argument("--max_steps", type=int, default=480, help="stop before the env's own truncation")
    ap.add_argument("--save_policy_success", action="store_true")
    ap.add_argument("--log", required=True)
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    config.update(task_name="item_assembly", setting="random", seed=args.scene_seed, gpu_id=args.gpu,
                  headless=True, eval_video_log=False, filter_dataset_saving=False)   # the evaluator disables the recorder
    gym_cfg = json.load(open(args.gym_config))
    act_cfg = EP.find_action_config(config)
    env, gym_cfg = EP.make_env_from_configs(config, gym_cfg, act_cfg)
    instruction = EP.extract_instruction_from_gym_config(gym_cfg)
    if instruction:
        env._current_instruction = instruction
    sync = int(config.get("eval_reset_sync_steps", 0))
    base = EP.RecordingEnvProxy(env, None, reset_sync_steps=sync) if sync > 0 else env
    hook = D.StepHook(base, probe=10**9)
    policy = PolicyClient(args.sock)
    rel_ref = D.load_rel_ref()

    rng = np.random.RandomState(args.scene_seed)
    log = open(args.log, "a")
    try:
        hook.reset(options={"save_data": False})
        start = saved_count(env) or 0
        attempts = 0
        while (saved_count(env) or 0) - start < args.target and attempts < args.max_attempts:
            attempts += 1
            ep_seed = int(rng.randint(0, 2**31 - 1))
            delay = int(rng.randint(args.delay_min, args.delay_max + 1))
            with EP.suppress_expert_output():
                feas = EP.check_episode_feasibility(base, seed=ep_seed)
            if not feas["feasible"]:
                log.write(json.dumps({"seed": ep_seed, "status": "infeasible"}) + "\n"); log.flush()
                continue
            ep_seed = EP.prepare_episode_reset(base, ep_seed)
            obs, _info = hook.reset(seed=ep_seed, options={"save_data": False})
            with EP.suppress_expert_output():
                plan = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
            snap0 = D.snapshot(env)
            z0 = {p: snap0[p]["T_obj"][2][3] for p in ("guijiao1", "guijiao2")}
            policy.reset()
            t0 = time.time()
            status, policy_success, success, switch_step, corr, phase, jump, sw_metrics = "abort", False, False, None, None, None, None, None
            lift_step, last, done = None, None, False
            while not done and hook.steps < args.max_steps and (lift_step is not None or hook.steps < args.t_abort):
                for a in policy.act(obs, instruction):              # one inference cycle, chunk executed open loop
                    last = format_action(a, env)
                    obs, _r, _term, trunc, _info = hook.step(last)
                    if env.get_wrapper_attr("is_task_success")():
                        policy_success = done = True
                        break
                    if EP.RecordingEnvProxy._as_done(trunc):
                        done = True
                        break
                    if lift_step is None and lifted(env, z0, args.lift_dz):
                        lift_step = hook.steps
                    if lift_step is not None and hook.steps >= lift_step + delay:
                        switch_step, done = hook.steps, True
                        break
            if policy_success:
                status = "policy_success"
            elif switch_step is not None:
                sw_metrics = D.docking_metrics(D.snapshot(env))
                synth, phase, jump = takeover_plan(env, plan, last, args.plan_lo, args.plan_hi, args.max_dq)
                cinfo = {"expert": args.expert}
                if args.expert == "v7":
                    # v7: resume the plan from phase p with grasp compensation (shared between the hands for large
                    # right-hand tilts), starting from the policy's last command; grippers hold that command
                    u = env.unwrapped
                    active = list(u.active_joint_ids)
                    q_start = {arm: torch.as_tensor(last).reshape(-1)[[active.index(j) for j in u.robot.get_joint_ids(name=arm, remove_mimic=True)]].numpy()
                               for arm in ("left_arm", "right_arm")}
                    rel1 = np.array(D.snapshot(env)["guijiao1"]["rel"])
                    tilt1 = float(np.degrees(np.arccos(np.clip(abs(rel1[:3, 0] @ rel_ref["guijiao1"][:3, 0]), -1, 1))))
                    synth, ci = D.compensated_plan(env, plan, phase, last, q_start, rel_ref, max_dq=args.max_dq,
                                                   max_off=args.max_off, split=args.split if tilt1 > args.tilt_gate else 0.0)
                    cinfo.update(ci)
                corr = D.relative_docking(env, hook, synth, args.max_steps, t_switch=max(1, args.servo_from - phase))
                corr.update(cinfo)
                success = bool(corr["success"])
                status = "takeover_success" if success else "takeover_fail"
            else:
                status = "no_lift" if lift_step is None else "no_switch"
            steps, trace = int(hook.steps), list(hook.trace)
            final_metrics = D.docking_metrics(D.snapshot(env))
            keep = success or (policy_success and args.save_policy_success)
            before = saved_count(env) or 0
            hook.reset(options={"save_data": bool(keep)})      # the recorder writes it only if it succeeded
            after = saved_count(env) or 0
            rec = {"seed": ep_seed, "status": status, "delay": delay, "lift_step": lift_step,
                   "switch_step": switch_step, "plan_phase": phase, "left_jump": jump, "switch_metrics": sw_metrics,
                   "steps": steps, "saved": after > before, "saved_total": after - start,
                   "corrective": corr, "final_metrics": final_metrics, "trace": trace, "wall_s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"[collect_dagger] attempt {attempts} seed {ep_seed} {status} lift={lift_step} switch={switch_step} "
                  f"saved={rec['saved']} total={rec['saved_total']}", flush=True)
        print(f"COLLECT_DAGGER_DONE saved={(saved_count(env) or 0) - start} attempts={attempts}", flush=True)
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"close failed: {exc}")


if __name__ == "__main__":
    main()
