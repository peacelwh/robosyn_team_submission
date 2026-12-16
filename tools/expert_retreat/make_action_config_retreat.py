#!/usr/bin/env python3
"""Rewrite the handle_basket expert (action_config.json) so that the left arm, after releasing the milk,
(1) holds still for HOLD steps with the gripper fully open, (2) lifts vertically by LIFT metres, and only then
(3) retreats to the monitor pose (kept at the lifted height).  The right arm's basket-carrying edges are untouched;
they are only shifted later in time because they sync on the left arm's retreat edge.

    make_action_config_retreat.py --src action_config.json --dst action_config_retreat.json [--hold 12] [--lift 0.08] [--lift-duration 15]
"""
import argparse, copy, json

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
ap.add_argument("--hold", type=int, default=12, help="steps to stand still after the gripper is fully open")
ap.add_argument("--lift", type=float, default=0.08, help="vertical (world z) lift in metres before retreating")
ap.add_argument("--lift-duration", type=int, default=15)
ap.add_argument("--monitor-duration", type=int, default=24)
ap.add_argument("--monitor-from", choices=["place", "retreat"], default="place",
                help="derive the final monitor pose from the place pose (original height, default) or from the lifted pose")
a = ap.parse_args()

cfg = json.load(open(a.src))
IK = {"ik_func": "env.action_bank_compute_ik", "qpos_seed": "env.affordance_datas['left_arm_milk_place_qpos']", "control_part": "left_arm"}
FLIP = {"name": "is_qpos_flip", "kwargs": {"qpos_ref": "env.affordance_datas['left_arm_init_qpos']", "qpos_ids": "env.agent_qpos_flip_ids",
        "threshold": "env.agent_qpos_flip_threshold", "mode": "env.agent_qpos_flip_mode", "return_inverse": True}}

# --- node: left_arm_milk_retreat_up_qpos = place pose lifted by `lift` along world z (extrinsic), IK seeded at the place qpos
retreat_node = {"left_arm_milk_retreat_up_qpos": {"name": "generate_affordances_from_src", "kwargs": {"affordance_infos": [
    {"src_key": "left_arm_milk_place_pose", "dst_key": "left_arm_milk_retreat_up_pose", "valid_funcs_name_kwargs_proc": [
        {"name": "no_validation", "kwargs": {}, "pass_processes": [
            {"name": "get_offset_pose", "kwargs": {"offset_value": a.lift, "direction": "z", "mode": "extrinsic"}}]}]},
    {"src_key": "left_arm_milk_retreat_up_pose", "dst_key": "left_arm_milk_retreat_up_qpos", "valid_funcs_name_kwargs_proc": [
        {"name": "get_ik_ret", "kwargs": dict(IK), "pass_processes": [{"name": "get_ik_qpos", "kwargs": dict(IK)}]}, copy.deepcopy(FLIP)]}]}}}

nodes = cfg["node"]["left_arm"]
names = [list(n.keys())[0] for n in nodes]
assert "left_arm_milk_retreat_up_qpos" not in names, "already converted"
i_place = names.index("left_arm_milk_place_qpos"); i_mon = names.index("left_arm_final_monitor_qpos")
assert i_mon == i_place + 1
nodes.insert(i_mon, retreat_node)

# --- monitor node: optionally derive from the lifted pose; by default it stays exactly as in the original expert
#     (same xy/height/orientation, IK seeded at the place qpos), only the path to it now starts from the lifted pose.
mon = nodes[i_mon + 1]["left_arm_final_monitor_qpos"]["kwargs"]["affordance_infos"]
assert mon[0]["src_key"] == "left_arm_milk_place_pose"
if a.monitor_from == "retreat":
    mon[0]["src_key"] = "left_arm_milk_retreat_up_pose"
    for proc in mon[1]["valid_funcs_name_kwargs_proc"]:
        if "kwargs" in proc and "qpos_seed" in proc["kwargs"]:
            proc["kwargs"]["qpos_seed"] = "env.affordance_datas['left_arm_milk_retreat_up_qpos']"
        for p in proc.get("pass_processes", []):
            if "qpos_seed" in p.get("kwargs", {}):
                p["kwargs"]["qpos_seed"] = "env.affordance_datas['left_arm_milk_retreat_up_qpos']"

# --- edges: replace left_move_basket_to_monitor by hold -> lift -> retreat
edges = cfg["edge"]["left_arm"]
labels = [list(e.keys())[0] for e in edges]
i_old = labels.index("left_move_basket_to_monitor")
new_edges = [
    {"left_place_hold": {"src": "left_arm_milk_place_qpos", "sink": "left_arm_milk_place_qpos", "duration": a.hold, "name": "stand_still",
                         "kwargs": {"agent_uid": "left_arm", "keypose_names": ["left_arm_milk_place_qpos", "left_arm_milk_place_qpos"]}}},
    {"left_place_to_retreat_up": {"src": "left_arm_milk_place_qpos", "sink": "left_arm_milk_retreat_up_qpos", "duration": a.lift_duration, "name": "plan_trajectory",
                         "kwargs": {"agent_uid": "left_arm", "keypose_names": ["left_arm_milk_place_qpos", "left_arm_milk_retreat_up_qpos"]}}},
    {"left_retreat_up_to_monitor": {"src": "left_arm_milk_retreat_up_qpos", "sink": "left_arm_final_monitor_qpos", "duration": a.monitor_duration, "name": "plan_trajectory",
                         "kwargs": {"agent_uid": "left_arm", "keypose_names": ["left_arm_milk_retreat_up_qpos", "left_arm_final_monitor_qpos"]}}},
]
edges[i_old:i_old + 1] = new_edges

# --- sync: hold waits for the gripper to be fully open; the right arm waits for the (new) retreat edge
sync = cfg["sync"]
assert sync.pop("left_move_basket_to_monitor") == {"depend_tasks": ["open1"]}
sync["left_place_hold"] = {"depend_tasks": ["open1"]}
assert sync["right_init_to_pre1"] == {"depend_tasks": ["left_move_basket_to_monitor"]}
sync["right_init_to_pre1"] = {"depend_tasks": ["left_retreat_up_to_monitor"]}
# keep the sync dict in schedule order for readability
order = ["close0", "left_grasp_to_lift", "open1", "left_place_hold", "right_init_to_pre1", "rclose0", "right_grasp_to_lift", "ropen1", "ending"]
cfg["sync"] = {k: sync[k] for k in order}

json.dump(cfg, open(a.dst, "w"), indent=4, ensure_ascii=False); open(a.dst, "a").write("\n")
print(f"wrote {a.dst}: hold={a.hold} lift={a.lift} m over {a.lift_duration} steps; monitor {a.monitor_duration} steps from {a.monitor_from}")
