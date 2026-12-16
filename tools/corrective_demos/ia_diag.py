#!/usr/bin/env python3
"""item_assembly diagnostics on the evaluator's own scenes.

For every accepted scene (same seed stream and expert feasibility filter as scripts/eval_policy.py) record
  * the in-hand pose of each part at the start of the splice phase (step --probe, default 150):
      rel_k = inv(T_ee_k) @ T_part_k   (right arm holds guijiao1, left arm holds guijiao2),
  * the final part poses and the outcome (success, steps).
Modes:
  expert : execute the scripted expert plan (create_demo_action_list) open loop;
  policy : run the submission policy (policy/robosyn_team, task manifest) exactly like the evaluator.
Simulator state is read for analysis only; the policy never sees it.

  cd <RoboSynChallenge root>; PYTHONPATH=... python ia_diag.py --mode policy --episodes 50 --seed 0 --out x.jsonl
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path.cwd()
sys.path.insert(0, str(REPO / "scripts"))
import eval_policy as EP  # noqa: E402  (official evaluator helpers)


def mat(x):
    x = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return x.reshape(-1, 4, 4)[0].astype(np.float64)


def snapshot(env):
    u = env.unwrapped
    robot, sim = u.robot, u.sim
    out = {}
    for arm, part in (("right_arm", "guijiao1"), ("left_arm", "guijiao2")):
        q = robot.get_qpos(name=arm)
        T_ee = mat(robot.compute_fk(qpos=q, name=arm, to_matrix=True))
        T_obj = mat(sim.get_rigid_object(part).get_local_pose(to_matrix=True))
        out[part] = {"T_ee": T_ee.tolist(), "T_obj": T_obj.tolist(), "rel": (np.linalg.inv(T_ee) @ T_obj).tolist()}
    return out


def docking_metrics(snap):
    """The task's own success quantities (item_assembly.py): axis angle (deg) and lateral offset (m) of the parts."""
    T1, T2 = np.array(snap["guijiao1"]["T_obj"]), np.array(snap["guijiao2"]["T_obj"])
    a1, a2 = T1[:3, 0] / np.linalg.norm(T1[:3, 0]), T2[:3, 0] / np.linalg.norm(T2[:3, 0])
    angle = float(np.degrees(np.arccos(np.clip(abs(a1 @ a2), -1, 1))))
    diff = T2[:3, 3] - T1[:3, 3]
    lateral = float(np.linalg.norm(diff - (diff @ a1) * a1))
    return {"axis_angle_deg": round(angle, 2), "lateral_m": round(lateral, 4), "center_dist_m": round(float(np.linalg.norm(diff)), 4)}


def _rot_align(a, b):
    """Rotation matrix taking unit vector a onto unit vector b (minimal rotation)."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (np.linalg.norm(v) ** 2))


def _ik(robot, T, seed_q, name):
    ret = robot.compute_ik(pose=torch.as_tensor(T, dtype=torch.float32)[None], joint_seed=torch.as_tensor(seed_q, dtype=torch.float32)[None], name=name)
    if ret is None:
        return None
    ok, q = ret
    ok = bool(torch.as_tensor(ok).reshape(-1)[0])
    return np.asarray(torch.as_tensor(q).reshape(-1, q.shape[-1])[0].cpu().numpy(), dtype=np.float64) if ok else None


def _axis_angle_rot(axis, deg):
    axis = axis / np.linalg.norm(axis); t = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def _step_toward(T_cur, T_goal, max_trans=0.01, max_rot_deg=3.0):
    """Pose a bounded step from T_cur towards T_goal (translation capped, rotation capped along the geodesic)."""
    T = np.eye(4)
    dp = T_goal[:3, 3] - T_cur[:3, 3]
    n = np.linalg.norm(dp)
    T[:3, 3] = T_cur[:3, 3] + (dp if n <= max_trans else dp * (max_trans / n))
    R_rel = T_cur[:3, :3].T @ T_goal[:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1, 1)))
    if ang < 1e-6:
        T[:3, :3] = T_goal[:3, :3]
        return T
    w = np.array([R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]])
    axis = w / max(np.linalg.norm(w), 1e-9)
    T[:3, :3] = T_cur[:3, :3] @ _axis_angle_rot(axis, min(ang, max_rot_deg))
    return T


ROLLS = (0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120, 180)


def corrective_docking(env, hook, hold_action, max_steps, d_pre=0.223, d_final=0.201, max_dq=0.02, every=3,
                       tol_pos=0.003, tol_ang=2.0, step_trans=0.01, step_rot=3.0):
    """Closed-loop expert for the final docking: the left arm holds; the right arm servos (bounded Cartesian steps,
    IK seeded at the current joints) so that guijiao1 lies on guijiao2's long axis, first d_pre then d_final ahead of
    it, axes aligned; the roll about the axis is free (searched).  Targets come from the true part poses every
    `every` steps (simulator state: used to generate demonstrations, never by the policy)."""
    u = env.unwrapped
    robot = u.robot
    active = list(u.active_joint_ids)
    idx = [active.index(j) for j in robot.get_joint_ids(name="right_arm", remove_mimic=True)]
    a = torch.as_tensor(hold_action).clone()
    q_cmd = a.reshape(-1)[idx].cpu().numpy().astype(np.float64)
    q_star, phase, n = None, "pre", 0
    info_out = {"ik_fail": 0, "ik_ok": 0, "phase_switch_step": None, "roll": None, "min_pos_err": None, "min_ang_err": None}
    roll = None
    while hook.steps < max_steps:
        if n % every == 0:
            snap = snapshot(env)
            T_ee1, T_o1, T_o2 = (np.array(snap["guijiao1"]["T_ee"]), np.array(snap["guijiao1"]["T_obj"]), np.array(snap["guijiao2"]["T_obj"]))
            x2 = T_o2[:3, 0] / np.linalg.norm(T_o2[:3, 0])
            d = d_pre if phase == "pre" else d_final
            R1s = _rot_align(T_o1[:3, 0], x2) @ T_o1[:3, :3]
            p1s = T_o2[:3, 3] + d * x2
            pos_err = float(np.linalg.norm(T_o1[:3, 3] - p1s))
            ang_err = float(np.degrees(np.arccos(np.clip(abs(T_o1[:3, 0] @ x2) / np.linalg.norm(T_o1[:3, 0]), -1, 1))))
            info_out["min_pos_err"] = pos_err if info_out["min_pos_err"] is None else min(info_out["min_pos_err"], pos_err)
            info_out["min_ang_err"] = ang_err if info_out["min_ang_err"] is None else min(info_out["min_ang_err"], ang_err)
            if phase == "pre" and pos_err < tol_pos and ang_err < tol_ang:
                phase, info_out["phase_switch_step"] = "final", hook.steps
                continue
            rel1 = np.linalg.inv(T_ee1) @ T_o1
            q_cur = robot.get_qpos(name="right_arm").reshape(-1).cpu().numpy()
            best = None
            for r in ((roll,) if roll is not None else ROLLS):
                T1s = np.eye(4); T1s[:3, :3] = _axis_angle_rot(x2, r) @ R1s; T1s[:3, 3] = p1s
                T_goal = T1s @ np.linalg.inv(rel1)
                q_new = _ik(robot, _step_toward(T_ee1, T_goal, step_trans, step_rot), q_cur, "right_arm")
                if q_new is not None:
                    best = (r, q_new)
                    break
            if best is None:
                info_out["ik_fail"] += 1
                roll = None                     # re-search the roll next time
            else:
                roll, q_star = best
                info_out["ik_ok"] += 1
                info_out["roll"] = roll
        if q_star is not None:
            q_cmd = q_cmd + np.clip(q_star - q_cmd, -max_dq, max_dq)
        a.reshape(-1)[idx] = torch.as_tensor(q_cmd, dtype=a.dtype)
        _o, _r, _t, trunc, _i = hook.step(a)
        n += 1
        if env.get_wrapper_attr("is_task_success")():
            info_out["success"] = True
            return info_out
        if EP.RecordingEnvProxy._as_done(trunc):
            break
    info_out["success"] = False
    return info_out

def residual_lateral_docking(env, hook, actions, max_steps, t_start=200, every=3, gain=0.5, max_corr=0.05):
    """Expert plan for both arms plus a translation-only residual on the right arm: every `every` steps the lateral
    offset of guijiao1 from guijiao2's long axis is measured (true poses) and the right end effector is shifted to
    cancel it (accumulated correction, gain `gain`, capped at `max_corr`).  The expert keeps all rotations."""
    u = env.unwrapped
    robot = u.robot
    active = list(u.active_joint_ids)
    idx = [active.index(j) for j in robot.get_joint_ids(name="right_arm", remove_mimic=True)]
    C = np.zeros(3)
    info_out = {"ik_fail": 0, "ik_ok": 0, "max_corr_m": 0.0}
    plan_len = len(actions)
    q_corr = None
    t = 0
    while hook.steps < max_steps:
        a = torch.as_tensor(actions[min(t, plan_len - 1)]).clone()
        t += 1
        if t >= t_start:
            q_plan = a.reshape(-1)[idx].cpu().numpy().astype(np.float64)
            if (t - t_start) % every == 0:
                snap = snapshot(env)
                T_o1, T_o2 = np.array(snap["guijiao1"]["T_obj"]), np.array(snap["guijiao2"]["T_obj"])
                x2 = T_o2[:3, 0] / np.linalg.norm(T_o2[:3, 0])
                v = T_o1[:3, 3] - T_o2[:3, 3]
                lat = v - (v @ x2) * x2
                C = C - gain * lat
                n = np.linalg.norm(C)
                if n > max_corr:
                    C *= max_corr / n
                info_out["max_corr_m"] = max(info_out["max_corr_m"], float(np.linalg.norm(C)))
            T_plan = mat(robot.compute_fk(qpos=torch.as_tensor(q_plan, dtype=torch.float32)[None], name="right_arm", to_matrix=True))
            T_tgt = T_plan.copy(); T_tgt[:3, 3] += C
            q_new = _ik(robot, T_tgt, q_corr if q_corr is not None else q_plan, "right_arm")
            if q_new is None:
                info_out["ik_fail"] += 1
            else:
                info_out["ik_ok"] += 1
                q_corr = q_new
            if q_corr is not None:
                a.reshape(-1)[idx] = torch.as_tensor(q_corr, dtype=a.dtype)
        _o, _r, _t, trunc, _i = hook.step(a)
        if env.get_wrapper_attr("is_task_success")():
            info_out["success"] = True
            return info_out
        if EP.RecordingEnvProxy._as_done(trunc):
            break
    info_out["success"] = False
    return info_out


# pose of guijiao1 in guijiao2's frame at the moment the scripted expert succeeds (mean of 10 successes, seed-0
# scenes): rotation close to identity; translation (0.203, -0.008, -0.015).  Lateral part zeroed for the target.
MATE_ROT = None


def _candidates(T1s, x2, T_ee1, rel1):
    """End-effector goals to try in order: the full docking pose, the same with guijiao1 rolled about guijiao2's axis,
    and finally the docking position with the current end-effector orientation (position-only correction)."""
    inv = np.linalg.inv(rel1)
    yield T1s @ inv
    for r in (15, -15, 30, -30):
        T = T1s.copy(); T[:3, :3] = _axis_angle_rot(x2, r) @ T1s[:3, :3]
        yield T @ inv
    T = (T1s @ inv).copy(); T[:3, :3] = T_ee1[:3, :3]
    yield T


def relative_docking(env, hook, actions, max_steps, t_switch=230, d_pre=0.02, every=3, step_trans=0.006,
                     step_rot=2.0, max_dq=0.02, tol_pos=0.003, settle=8, retry_after=80, max_retries=2, backoff=0.03):
    """Closed-loop expert v3: the left arm follows the expert plan to its end (then holds); from t_switch the right
    arm servos (bounded Cartesian steps, IK seeded at the current joints) so that guijiao1 reaches the docking pose
    defined relative to the *actual* guijiao2: on guijiao2's long axis, d_pre then 0 behind the contact distance
    0.203 m, with guijiao1's current rotation aligned minimally to guijiao2's axis."""
    u = env.unwrapped
    robot = u.robot
    active = list(u.active_joint_ids)
    ridx = [active.index(j) for j in robot.get_joint_ids(name="right_arm", remove_mimic=True)]
    plan_len = len(actions)
    info_out = {"ik_fail": 0, "ik_ok": 0, "phase_switch_step": None, "min_pos_err": None}
    q_cmd, q_star, phase, t, n = None, None, "pre", 0, 0
    retry_left, retries_done = max_retries, 0
    info_out["retries"] = 0
    while hook.steps < max_steps:
        a = torch.as_tensor(actions[min(t, plan_len - 1)]).clone()
        t += 1
        if t >= t_switch:
            if q_cmd is None:
                q_cmd = a.reshape(-1)[ridx].cpu().numpy().astype(np.float64)
            if n % every == 0:
                snap = snapshot(env)
                T_ee1, T_o1, T_o2 = (np.array(snap["guijiao1"]["T_ee"]), np.array(snap["guijiao1"]["T_obj"]), np.array(snap["guijiao2"]["T_obj"]))
                x2 = T_o2[:3, 0] / np.linalg.norm(T_o2[:3, 0])
                d = 0.203 + (d_pre if phase == "pre" else -0.002)
                T1s = np.eye(4)
                T1s[:3, :3] = _rot_align(T_o1[:3, 0], x2) @ T_o1[:3, :3]
                T1s[:3, 3] = T_o2[:3, 3] + d * x2
                pos_err = float(np.linalg.norm(T_o1[:3, 3] - T1s[:3, 3]))
                info_out["min_pos_err"] = pos_err if info_out["min_pos_err"] is None else min(info_out["min_pos_err"], pos_err)
                if phase == "pre" and pos_err < tol_pos and t > plan_len - 40:
                    phase, info_out["phase_switch_step"] = "final", hook.steps
                # stuck (no success `retry_after` steps into the servo): back off along guijiao2's axis, then re-approach
                if retry_left > 0 and phase != "backoff" and n >= retry_after * (retries_done + 1):
                    phase, retry_left, retries_done = "backoff", retry_left - 1, retries_done + 1
                    info_out["retries"] = retries_done
                if phase == "backoff":
                    T1s[:3, 3] = T_o2[:3, 3] + (0.203 + backoff) * x2
                    if float(np.linalg.norm(T_o1[:3, 3] - T1s[:3, 3])) < 0.006:
                        phase = "pre"
                rel1 = np.linalg.inv(T_ee1) @ T_o1
                q_cur = robot.get_qpos(name="right_arm").reshape(-1).cpu().numpy()
                q_new = None
                for cand in _candidates(T1s, x2, T_ee1, rel1):          # full pose, rolled poses, position only
                    q_new = _ik(robot, _step_toward(T_ee1, cand, step_trans, step_rot), q_cur, "right_arm")
                    if q_new is not None:
                        break
                if q_new is None:
                    info_out["ik_fail"] += 1
                else:
                    info_out["ik_ok"] += 1
                    q_star = q_new
            n += 1
            if q_star is not None:
                q_cmd = q_cmd + np.clip(q_star - q_cmd, -max_dq, max_dq)
            a.reshape(-1)[ridx] = torch.as_tensor(q_cmd, dtype=a.dtype)
        _o, _r, _t, trunc, _i = hook.step(a)
        if env.get_wrapper_attr("is_task_success")():
            info_out["success"] = True
            return info_out
        if EP.RecordingEnvProxy._as_done(trunc):
            break
    info_out["success"] = False
    return info_out


REL_REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rel_ref.json")


def _comp_target(T_ee_plan, rel_ref, rel_act):
    """End-effector pose that puts the held part where the plan expects it (axis direction and centre of
    T_ee_plan @ rel_ref) given its actual in-hand pose rel_act; the planned EE rotation is changed only by the
    minimal rotation that aligns the part's axis (tubes: roll about the axis does not matter for docking)."""
    T_obj = T_ee_plan @ rel_ref
    R0 = T_ee_plan[:3, :3]
    R = _rot_align(R0 @ rel_act[:3, 0], T_obj[:3, 0]) @ R0
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = T_obj[:3, 3] - R @ rel_act[:3, 3]
    return T


def _comp_target_obj(T_ee_plan, T_obj_des, rel_act):
    """End-effector pose that puts the held part's axis along T_obj_des's x axis and its centre at T_obj_des's origin,
    given its actual in-hand pose rel_act; the planned EE rotation changes only by the minimal axis-aligning rotation."""
    R0 = T_ee_plan[:3, :3]
    R = _rot_align(R0 @ rel_act[:3, 0], T_obj_des[:3, 0]) @ R0
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = T_obj_des[:3, 3] - R @ rel_act[:3, 3]
    return T


def _partial_rot(a, b, frac):
    """Rotation about a x b by `frac` of the angle from unit vector a to b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); n = np.linalg.norm(v)
    if n < 1e-9:
        return np.eye(3)
    return _axis_angle_rot(v / n, frac * np.degrees(np.arctan2(n, float(a @ b))))


def compensated_plan(env, plan, phase, hold, q_start, rel_ref, max_dq=0.02, max_off=0.6, split=0.0):
    """Closed-loop expert v5/v7, grasp compensation: from plan step `phase` on, each arm executes the scripted joint
    trajectory plus a correction offset, off_i = IK(target_i) - q_plan_i, where target_i is the end-effector pose that
    moves the held part as the plan intends for the reference grasp rel_ref (mean in-hand pose of successful expert
    episodes) given its actual in-hand pose now.  IK is seeded at the plan's own configuration (same solution branch);
    only the offset is rate-limited (|d off| <= max_dq per step), so the plan keeps its own speed.  The offset starts
    at q_start - q_plan[phase] (0 for the expert, the policy's deviation for a takeover).
    split > 0 (v7): docking only constrains the parts' relative pose, so the whole expected docking configuration is
    rotated by `split` x the right-hand part's tilt (about guijiao2's centre): guijiao2 is tilted towards guijiao1 and
    the right arm corrects only the rest.  Non-arm dims come from `hold` (or the plan).  Returns (actions, info)."""
    u = env.unwrapped
    robot = u.robot
    active = list(u.active_joint_ids)
    snap = snapshot(env)
    info = {"ik_fail": 0, "split": split}
    arms = (("right_arm", "guijiao1"), ("left_arm", "guijiao2"))
    idx, rel_act, Q, off, tgt, seq, big = {}, {}, {}, {}, {}, {}, {}
    for arm, part in arms:
        idx[arm] = [active.index(j) for j in robot.get_joint_ids(name=arm, remove_mimic=True)]
        rel_act[arm] = np.array(snap[part]["rel"])
        dev = float(np.degrees(np.arccos(np.clip(abs(rel_act[arm][:3, 0] @ rel_ref[part][:3, 0]), -1, 1))))
        info[f"{part}_axis_dev_deg"] = round(dev, 2)
        Q[arm] = np.stack([torch.as_tensor(plan[i]).reshape(-1)[idx[arm]].numpy() for i in range(len(plan))]).astype(np.float64)
        off[arm] = np.asarray(q_start[arm], dtype=np.float64) - Q[arm][phase]
        tgt[arm], seq[arm], big[arm] = np.zeros(len(idx[arm])), [], 0.0
    for i in range(phase, len(plan)):
        Tp = {arm: mat(robot.compute_fk(qpos=torch.as_tensor(Q[arm][i], dtype=torch.float32)[None], name=arm, to_matrix=True))
              for arm, _ in arms}
        T1e, T2e = Tp["right_arm"] @ rel_ref["guijiao1"], Tp["left_arm"] @ rel_ref["guijiao2"]
        T1d, T2d = T1e.copy(), T2e.copy()
        if split > 0:
            G = _partial_rot(T1e[:3, 0], Tp["right_arm"][:3, :3] @ rel_act["right_arm"][:3, 0], split)
            T2d[:3, :3] = G @ T2e[:3, :3]
            T1d[:3, :3] = G @ T1e[:3, :3]
            T1d[:3, 3] = T2e[:3, 3] + G @ (T1e[:3, 3] - T2e[:3, 3])
        for arm, T_des in (("right_arm", T1d), ("left_arm", T2d)):
            q = _ik(robot, _comp_target_obj(Tp[arm], T_des, rel_act[arm]), Q[arm][i], arm)
            if q is None or np.max(np.abs(q - Q[arm][i])) > max_off:
                info["ik_fail"] += 1                         # keep the last good correction
            else:
                tgt[arm] = q - Q[arm][i]
                big[arm] = max(big[arm], float(np.max(np.abs(tgt[arm]))))
            off[arm] = off[arm] + np.clip(tgt[arm] - off[arm], -max_dq, max_dq)
            seq[arm].append(Q[arm][i] + off[arm])
    for arm, _ in arms:
        info[f"{arm}_max_off_rad"] = round(big[arm], 3)
    out = []
    for k, i in enumerate(range(phase, len(plan))):
        a = (torch.as_tensor(plan[i]) if hold is None else torch.as_tensor(hold)).clone()
        for arm, _ in arms:
            a.reshape(-1)[idx[arm]] = torch.as_tensor(seq[arm][k], dtype=a.dtype)
        out.append(a)
    return out, info


def load_rel_ref(path=REL_REF):
    return {k: np.array(v) for k, v in json.load(open(path)).items()}


class StepHook:
    """Forwards everything to the wrapped env; counts env.step calls and snapshots at the probe step."""

    def __init__(self, env, probe):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_probe", probe)
        object.__setattr__(self, "steps", 0)
        object.__setattr__(self, "probe_snap", None)
        object.__setattr__(self, "trace", [])

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_env"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_env"), name, value)

    def step(self, action):
        env = object.__getattribute__(self, "_env")
        ret = env.step(action)
        n = object.__getattribute__(self, "steps") + 1
        object.__setattr__(self, "steps", n)
        if n == object.__getattribute__(self, "_probe"):
            object.__setattr__(self, "probe_snap", snapshot(env))
        if n % 10 == 0:
            snap = snapshot(env)
            m = docking_metrics(snap)
            m["t"] = n
            for part in ("guijiao1", "guijiao2"):
                m[f"{part}_z"] = round(snap[part]["T_obj"][2][3], 4)
                m[f"{part}_rel_pos"] = [round(v, 4) for v in np.array(snap[part]["rel"])[:3, 3]]
            object.__getattribute__(self, "trace").append(m)
        return ret

    def reset(self, *a, **k):
        object.__setattr__(self, "steps", 0)
        object.__setattr__(self, "probe_snap", None)
        object.__setattr__(self, "trace", [])
        return object.__getattribute__(self, "_env").reset(*a, **k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["expert", "policy", "closed", "residual", "relative", "v5", "v6", "v7"], required=True)
    ap.add_argument("--comp_from", type=int, default=100, help="v5/v6: plan step at which grasp compensation starts")
    ap.add_argument("--tilt_gate", type=float, default=10.0, help="v6: in-hand axis deviation (deg) above which v4 is used")
    ap.add_argument("--max_off", type=float, default=0.6, help="v5/v6/v7: largest per-joint IK correction (rad) accepted")
    ap.add_argument("--split", type=float, default=0.5, help="v7: share of a large right-hand tilt taken by the left hand")
    ap.add_argument("--switch", type=int, default=230)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setting", default="random")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--probe", type=int, default=150)
    ap.add_argument("--config", default="policy/robosyn_team/deploy_policy.yml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config))
    config.update(task_name="item_assembly", setting=args.setting, seed=args.seed, gpu_id=args.gpu,
                  headless=True, eval_video_log=False)
    gym_cfg = EP.find_gym_config(config)
    act_cfg = EP.find_action_config(config)
    max_steps, _, _ = EP.resolve_episode_max_steps(config, gym_cfg)
    env, gym_cfg = EP.make_env_from_configs(config, gym_cfg, act_cfg)
    instruction = EP.extract_instruction_from_gym_config(gym_cfg)
    if instruction:
        env._current_instruction = instruction
    sync = int(config.get("eval_reset_sync_steps", 0))
    base = EP.RecordingEnvProxy(env, None, reset_sync_steps=sync) if sync > 0 else env
    hook = StepHook(base, args.probe)

    policy_pkg = model = None
    if args.mode == "policy":
        policy_pkg = EP.load_policy_adapter(config["policy_name"])
        model = policy_pkg.get_model(config)

    rng = np.random.RandomState(args.seed)
    seen = set()
    if os.path.exists(args.out):           # resume: scenes already recorded (same seed stream) are skipped
        for line in open(args.out):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("mode") == args.mode and r.get("seed") == args.seed and r.get("setting") == args.setting:
                seen.add(int(r["episode_seed"]))
    out = open(args.out, "a")
    done = len(seen)
    while done < args.episodes:
        ep_seed = int(rng.randint(0, 2**31 - 1))
        if ep_seed in seen:
            continue
        with EP.suppress_expert_output():
            feas = EP.check_episode_feasibility(base, seed=ep_seed)
        if not feas["feasible"]:
            continue
        ep_seed = EP.prepare_episode_reset(base, ep_seed)
        obs, info = hook.reset(seed=ep_seed, options={"save_data": False})
        success, t0 = False, time.time()
        corr = None
        if args.mode == "closed":
            with EP.suppress_expert_output():
                actions = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
            plan_len = len(actions)
            for t in range(min(args.switch, plan_len)):
                obs, _r, _term, trunc, info = hook.step(actions[t])
                if env.get_wrapper_attr("is_task_success")():
                    success = True
                    break
            if not success:
                corr = corrective_docking(env, hook, actions[min(args.switch, plan_len) - 1], max_steps)
                success = bool(corr["success"])
        elif args.mode == "relative":
            with EP.suppress_expert_output():
                actions = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
            plan_len = len(actions)
            corr = relative_docking(env, hook, actions, max_steps, t_switch=args.switch)
            success = bool(corr["success"])
        elif args.mode in ("v5", "v6", "v7"):
            with EP.suppress_expert_output():
                actions = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
            plan_len = len(actions)
            for t in range(args.comp_from):
                obs, _r, _term, trunc, info = hook.step(actions[t])
                if env.get_wrapper_attr("is_task_success")():
                    success = True
                    break
            if not success:
                u = env.unwrapped
                active = list(u.active_joint_ids)
                q_start = {arm: torch.as_tensor(actions[args.comp_from - 1]).reshape(-1)[[active.index(j) for j in u.robot.get_joint_ids(name=arm, remove_mimic=True)]].numpy()
                           for arm in ("left_arm", "right_arm")}
                rel_ref = load_rel_ref()
                split = 0.0
                if args.mode == "v7":                           # tilt measured before planning: share large tilts
                    rel1 = np.array(snapshot(env)["guijiao1"]["rel"])
                    tilt1 = float(np.degrees(np.arccos(np.clip(abs(rel1[:3, 0] @ rel_ref["guijiao1"][:3, 0]), -1, 1))))
                    split = args.split if tilt1 > args.tilt_gate else 0.0
                synth, cinfo = compensated_plan(env, actions, args.comp_from, None, q_start, rel_ref, max_off=args.max_off, split=split)
                # v6: large in-hand tilt -> the IK offsets saturate; plain v4 (plan + relative servo) is better there
                if args.mode == "v6" and max(cinfo["guijiao1_axis_dev_deg"], cinfo["guijiao2_axis_dev_deg"]) > args.tilt_gate:
                    synth, cinfo["branch"] = list(actions[args.comp_from:]), "v4"
                else:
                    cinfo["branch"] = "v5"
                corr = relative_docking(env, hook, synth, max_steps, t_switch=max(1, args.switch - args.comp_from))
                corr.update(cinfo)
                success = bool(corr["success"])
        elif args.mode == "residual":
            with EP.suppress_expert_output():
                actions = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
            plan_len = len(actions)
            corr = residual_lateral_docking(env, hook, actions, max_steps, t_start=args.switch)
            success = bool(corr["success"])
        elif args.mode == "expert":
            with EP.suppress_expert_output():
                actions = env.get_wrapper_attr("create_demo_action_list")(action_sentence=0)
            plan_len = len(actions)
            t = 0
            while hook.steps < max_steps:          # after the plan ends, hold the last command (settling)
                a = actions[min(t, plan_len - 1)]
                t += 1
                obs, _r, _term, trunc, info = hook.step(a)
                if env.get_wrapper_attr("is_task_success")():
                    success = True
                    break
                if EP.RecordingEnvProxy._as_done(trunc):
                    break
        else:
            policy_pkg.reset_model(model)
            while hook.steps < max_steps:
                obs, info, trunc, _times = policy_pkg.eval(hook, model, obs)
                if env.get_wrapper_attr("is_task_success")():
                    success = True
                    break
                if EP.RecordingEnvProxy._as_done(trunc):
                    break
        fin = snapshot(env)
        rec = {"mode": args.mode, "setting": args.setting, "seed": args.seed, "episode": done, "episode_seed": ep_seed,
               "success": bool(success), "steps": int(hook.steps), "probe_step": args.probe,
               "plan_len": int(plan_len) if args.mode in ("expert", "closed", "residual", "relative", "v5", "v6", "v7") else None, "corrective": corr,
               "probe": hook.probe_snap, "final": fin, "final_metrics": docking_metrics(fin), "trace": hook.trace,
               "wall_s": round(time.time() - t0, 1)}
        out.write(json.dumps(rec) + "\n"); out.flush()
        done += 1
        print(f"[ia_diag] {args.mode} ep {done}/{args.episodes} seed {ep_seed} success={success} steps={hook.steps}", flush=True)
    print("IA_DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
