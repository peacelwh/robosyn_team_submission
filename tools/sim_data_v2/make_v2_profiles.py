#!/usr/bin/env python3
"""Build the finals sim-data v2 randomization profiles (2026-11-03).

Input : the organizers' expanded random configs  bundle_data/configs/<task>/random/gym_config.json
Output: <out>/<task>/<profile>/gym_config.json  + v2_spec.json (spec and a line per change)

Only existing EmbodiChain / RoboSynChallenge event functors are used:
  randomize_rigid_object_scale          EmbodiChain randomization/geometry.py (sets ABSOLUTE body_scale per axis)
  randomize_visual_material             EmbodiChain randomization/visual.py (tiers original / library / solid)
  randomize_light                       unchanged ranges, interval(10) -> reset
  replace_distractor_slots_from_library robosynchallenge/managers/events.py (folder_path + patterns pools)
Every official range is kept (nothing narrower than the organizers' random config).
"""
import argparse, copy, json, os
from collections import OrderedDict

TABLE_TOP = 0.825  # table cube centre z 0.775, size z 0.1

# Look-alike distractor assets.  Only z-up or flat meshes: the slot functor sets an absolute yaw-only rotation and
# ignores init_rot, so y-up meshes (bottle.obj, pen_holder.obj, Basket) would spawn lying on their side.
# zoff = spawn height of the mesh origin above the table top at the largest scale (+ ~5 mm).
ASSETS = {
    "milkbox":    dict(folder="assets/MilkBox/source", file="Milk_Packaging.glb", scale=[0.0066, 0.0067, 0.0066],
                       zoff=0.006, mass=0.025, desc="milk box 4.3x4.4x10 cm"),
    "beaker":     dict(folder="assets/Beaker", file="beaker.ply", scale=[1.0, 1.0, 1.0],
                       zoff=0.006, mass=0.05, desc="beaker 6.5x6x7.2 cm"),
    "cuboid":     dict(folder="assets/Pen", file="a6_cuboid_centered.obj", scale=[1.0, 1.0, 1.0],
                       zoff=0.035, mass=0.03, desc="cuboid box 7x4.7x4.7 cm"),
    "atomic_pen": dict(folder="assets/Pen", file="atomic_pen_centered.obj", scale=[1.0, 1.0, 1.0],
                       zoff=0.012, mass=0.005, desc="pen 15x1.2x0.9 cm"),
    "the_pen":    dict(folder="assets/Pen", file="the_pen.obj", scale=[1.0, 1.6, 1.6],
                       zoff=0.015, mass=0.005, desc="pen 14x1.5x1.5 cm"),
    "tube20":     dict(folder="assets/guijiao_standard", file="2guijiao_standard.ply", scale=[1.8, 1.7, 1.7],
                       zoff=0.03, mass=0.01, desc="centrifuge tube 20x3.9 cm"),
    "tomato":     dict(folder="assets/tomato/tomato_asset_simready", file="asset_simready.obj", scale=[0.8, 0.8, 0.8],
                       zoff=0.006, mass=0.1, desc="tomato 5.4x4.2x5.6 cm"),
    "apple":      dict(folder="assets/Apple", file="apple2.ply", scale=[0.09, 0.09, 0.09],
                       zoff=0.045, mass=0.1, desc="apple ~7 cm"),
    # multi-file pools from the organizers' distractor library (same meshes as the table_rearrangement targets)
    "forks":      dict(folder="robosynchallenge/Distractor/tableware/fork", file="standard_fork_scale.ply",
                       pattern="\\.ply$", scale=[1.0, 1.0, 1.0], zoff=0.015, mass=0.01, desc="library forks (3 meshes)"),
    "spoons":     dict(folder="robosynchallenge/Distractor/tableware/spoon", file="standard_spoon_a_rescale.ply",
                       pattern="\\.ply$", scale=[1.0, 1.0, 1.0], zoff=0.015, mass=0.01, desc="library spoons (7 meshes)"),
}
ATTRS = {"contact_offset": 0.003, "rest_offset": 0.001, "restitution": 0.01, "static_friction": 0.8,
         "dynamic_friction": 0.6, "max_depenetration_velocity": 1.0, "min_position_iters": 32, "min_velocity_iters": 8}
MATERIAL_EXTRA = {"solid_texture_count": 256, "metallic_range": [0.0, 0.4], "roughness_range": [0.3, 1.0]}
TEX = "assets/background_texture/100"
COLOR = [[0.05, 0.05, 0.05], [1.0, 1.0, 1.0]]

# scale: uid -> [[fx_lo, fy_lo, fz_lo], [fx_hi, fy_hi, fz_hi]] factors on the configured body_scale, MESH axes,
#        sampled independently per axis.  Objects whose expert targets are fixed offsets from the origin that move
#        with size (basket handle +0.17 m, mixer switch, test-tube rack holes) are not scaled.
# near : same-class / look-alike distractor slots: xy box (env-local), avoid = target uids, min_dist from them.
SPEC = {
    # v2c (11-03 04:20) after smokes/ablations on the organizers' seeds: distractor boxes only BEHIND (larger x) or OUTSIDE
    # (larger |y|) the targets -- never between the robot and a target or on a carry/handover path, which the open-loop
    # expert does not avoid; scale x0.85-1.15 with the grasp-width axis <= x1.05-1.1.
    "handle_basket": dict(
        # milk axis 2 >= x1.13 failed 2/8 (grasp width); no-scale with these boxes 8/8
        scale={"milk": [[0.85, 0.85, 0.85], [1.15, 1.15, 1.05]]},
        near=[dict(asset="cuboid", xy=[[0.50, 0.15], [0.92, 0.45]], avoid=["milk", "basket"], d=0.11, p=0.7),
              dict(asset="beaker", xy=[[0.50, 0.15], [0.92, 0.45]], avoid=["milk", "basket"], d=0.11, p=0.6)]),
    "water_pouring": dict(
        # v2 13/16: cup knocked with a beaker 11 cm in front of it; short/tall cups
        scale={"cup": [[0.9, 0.9, 0.9], [1.1, 1.1, 1.15]], "bottle": [[0.9, 0.9, 0.9], [1.1, 1.1, 1.1]]},
        near=[dict(asset="milkbox", xy=[[0.78, -0.40], [0.95, 0.00]], avoid=["bottle", "cup"], d=0.12, p=0.7),
              dict(asset="beaker", xy=[[0.80, 0.02], [0.95, 0.45]], avoid=["bottle", "cup"], d=0.12, p=0.7)]),
    "items_handover": dict(
        table_top=0.875,  # table height randomised +-5 cm; targets spawn at 0.884
        # pen scaling alone 3/8 (fixed handover offsets along the pen) -> pen unscaled; holder height scaling 0/4 ->
        # only the holder diameter varies (holder-only 7/8); distractors in the middle (handover zone) 3/6 -> behind
        scale={"holder": [[0.9, 1.0, 0.9], [1.15, 1.0, 1.15]]},
        near=[dict(asset="tube20", xy=[[0.78, -0.45], [0.95, -0.10]], avoid=["pen", "holder"], d=0.13, p=0.7),
              dict(asset="beaker", xy=[[0.80, 0.10], [0.95, 0.45]], avoid=["pen", "holder"], d=0.13, p=0.6)]),
    "manipulate_pipette": dict(
        scale={"beaker1": [[0.85, 0.85, 0.85], [1.2, 1.2, 1.15]]}, transparent=["beaker1"],
        near=[dict(asset="milkbox", xy=[[0.38, -0.05], [0.76, 0.32]], avoid=["beaker1", "pipette"], d=0.12, p=0.7),
              dict(asset="atomic_pen", xy=[[0.33, -0.43], [0.84, -0.12]], avoid=["beaker1", "pipette"], d=0.13, p=0.6)]),
    "mixer_operating": dict(
        # v2 21/23 with beaker radial up to x1.19
        scale={"beaker": [[0.9, 0.9, 0.9], [1.1, 1.1, 1.15]]}, transparent=["beaker"],
        near=[dict(asset="milkbox", xy=[[0.70, -0.45], [0.95, -0.33]], avoid=["beaker", "beaker_mixer"], d=0.12, p=0.7),
              dict(asset="cuboid", xy=[[0.70, -0.45], [0.95, -0.33]], avoid=["beaker", "beaker_mixer"], d=0.12, p=0.5)]),
    "sample_loading": dict(
        scale={"cube": [[0.95, 0.95, 0.92], [1.0, 1.0, 1.08]]}, transparent=["cube"],
        near=[dict(asset="atomic_pen", xy=[[0.78, -0.45], [0.95, -0.05]], avoid=["cube", "rack"], d=0.13, p=0.7),
              dict(asset="tube20", xy=[[0.30, -0.45], [0.95, -0.40]], avoid=["cube", "rack"], d=0.13, p=0.5)]),
    "item_assembly": dict(
        scale={"guijiao1": [[1.0, 0.9, 0.9], [1.0, 1.1, 1.1]], "guijiao2": [[1.0, 0.9, 0.9], [1.0, 1.1, 1.1]]},
        near=[dict(asset="atomic_pen", xy=[[0.72, -0.40], [0.95, -0.10]], avoid=["guijiao1", "guijiao2"], d=0.13, p=0.7),
              dict(asset="the_pen", xy=[[0.68, 0.10], [0.95, 0.40]], avoid=["guijiao1", "guijiao2"], d=0.13, p=0.6)]),
    "drawer_open_place": dict(
        # near distractors left of the tomato 3/4 vs none 4/4 -> behind the tomato only
        scale={"duck": [[0.85, 0.85, 0.85], [1.15, 1.15, 1.15]]},
        near=[dict(asset="apple", xy=[[0.90, 0.20], [1.02, 0.45]], avoid=["duck", "drawer"], d=0.10, p=0.7),
              dict(asset="cuboid", xy=[[0.90, 0.20], [1.02, 0.45]], avoid=["duck", "drawer"], d=0.10, p=0.5)]),
    "table_rearrangement": dict(
        scale={"fork": [[0.8, 0.8, 0.8], [1.2, 1.2, 1.2]], "spoon": [[0.8, 0.8, 0.8], [1.2, 1.2, 1.2]],
               "plate": [[0.9, 0.9, 0.9], [1.1, 1.1, 1.1]]},
        near=[dict(asset="forks", xy=[[0.30, 0.24], [0.75, 0.45]], avoid=["fork", "spoon", "plate"], d=0.12, p=0.6),
              dict(asset="spoons", xy=[[0.30, -0.45], [0.75, -0.24]], avoid=["fork", "spoon", "plate"], d=0.12, p=0.6)],
        move_library_after="init_spoon_pose"),
    "click_bell": dict(
        scale={},
        near=[dict(asset="tomato", xy=[[0.25, -0.45], [1.0, 0.45]], avoid=["button"], d=0.10, p=0.7),
              dict(asset="cuboid", xy=[[0.25, -0.45], [1.0, 0.45]], avoid=["button"], d=0.11, p=0.5)]),
}


def scale_event(uid, base, f):
    rng = [[round(b * x, 7) for b, x in zip(base, f[0])], [round(b * x, 7) for b, x in zip(base, f[1])]]
    return {"func": "randomize_rigid_object_scale", "mode": "reset",
            "params": {"entity_cfg": {"uid": uid}, "scale_factor_range": rng, "same_scale_all_axes": False}}, rng


def material_event(uid, p_original, p_library, p_solid):
    return {"func": "randomize_visual_material", "mode": "reset",
            "params": {"entity_cfg": {"uid": uid, "link_names": [".*"]}, "texture_path": TEX, "base_color_range": COLOR,
                       "p_original": p_original, "p_library": p_library, "p_solid": p_solid, **MATERIAL_EXTRA}}


def make_profile(task, cfg, spec):
    cfg = copy.deepcopy(cfg)
    ev = cfg["env"]["events"]
    log = []
    by_uid = {r["uid"]: r for r in cfg["rigid_object"]}

    # 1) lighting + materials once per episode (FAQ: lighting fixed within an episode); larger solid-colour palette
    for k, e in ev.items():
        if e["func"] in ("randomize_light", "randomize_visual_material") and e.get("mode") == "interval":
            e["mode"] = "reset"; e.pop("interval_step", None)
            log.append(f"{k}: mode interval/10 steps -> reset (once per episode)")
        if e["func"] == "randomize_visual_material":
            if e["params"]["entity_cfg"]["uid"] == "CobotMagic":
                e["params"].setdefault("solid_texture_count", 256)
                log.append(f"{k}: + solid_texture_count 256 (default palette 32)")
            else:
                for kk, vv in MATERIAL_EXTRA.items():
                    e["params"].setdefault(kk, vv)
                log.append(f"{k}: + solid_texture_count 256, metallic [0,0.4], roughness [0.3,1] (library tier)")

    front = OrderedDict()
    # 2) target size: before every pose / prepare_extra_attr / register_info_to_env / distractor event
    for uid, f in spec.get("scale", {}).items():
        base = by_uid[uid].get("body_scale") or [1.0, 1.0, 1.0]
        front[f"v2_scale_{uid}"], rng = scale_event(uid, base, f)
        log.append(f"v2_scale_{uid}: new; body_scale {base} x U{f[0]}..{f[1]} (per mesh axis) -> {rng}")
    # 3) transparent (BSDF glass) objects that the official config never randomises
    for uid in spec.get("transparent", []):
        front[f"v2_material_{uid}"] = material_event(uid, 0.5, 0.2, 0.3)
        log.append(f"v2_material_{uid}: new; p_original 0.5 (keeps the startup BSDF glass) / library 0.2 / solid 0.3")
    events = OrderedDict(list(front.items()) + list(ev.items()))

    # 4) same-class distractor slots near the targets: one slot functor per look-alike asset
    top = spec.get("table_top", TABLE_TOP)
    near = OrderedDict()
    for i, nd in enumerate(spec.get("near", [])):
        a = ASSETS[nd["asset"]]
        slot = f"distractor_s{i}"
        attrs = dict(ATTRS, mass=a["mass"])
        hide_z = -10.0 - 0.5 * (i + 1)
        cfg["rigid_object"].append({"uid": slot, "shape": {"shape_type": "Mesh", "fpath": f"{a['folder']}/{a['file']}",
                                                             "compute_uv": True},
                                    "attrs": attrs, "body_scale": a["scale"], "init_pos": [0.0, 0.0, hide_z],
                                    "init_rot": [0, 0, 0], "max_convex_hull_num": 8})
        (lx, ly), (hx, hy) = nd["xy"]
        z = round(top + a["zoff"], 4)
        pattern = a.get("pattern", "^" + a["file"].replace(".", "\\.") + "$")
        near[f"v2_near{i}_{nd['asset']}"] = {
            "func": "replace_distractor_slots_from_library", "mode": "reset",
            "params": {"entity_cfgs": [{"uid": slot}], "folder_path": a["folder"], "patterns": [pattern],
                       "exts": [os.path.splitext(a["file"])[1]], "position_ranges": [[[lx, ly, z], [hx, hy, z + 0.005]]],
                       "appear_probs": [nd["p"]], "z_rotation_ranges": [[-180.0, 180.0]],
                       "hide_position": [0.0, 0.0, hide_z], "avoid_uids": nd["avoid"],
                       "min_distance_to_avoid": nd["d"], "max_resample_attempts": 100, "physics_update_step": 1}}
        log.append(f"v2_near{i}_{nd['asset']}: new slot {slot} = {a['desc']}, xy [{lx},{ly}]..[{hx},{hy}] z {z}, "
                   f"appear p={nd['p']}, >= {nd['d']} m from {nd['avoid']}, yaw U[-180,180]")
        if "pattern" not in a:
            # single-file pool -> deterministic pool uid.  These events must come AFTER the slot functor: the event
            # manager resolves entity_cfg uids functor by functor in dict order and the pool object is created by
            # the slot functor's constructor.  Scaling after placement is safe: zoff covers the x1.2 size.
            pool = f"distractor_pool_000_{os.path.splitext(a['file'])[0]}"
            near[f"v2_near{i}_{nd['asset']}_scale"], rng = scale_event(pool, a["scale"], [[0.8] * 3, [1.2] * 3])
            log.append(f"v2_near{i}_{nd['asset']}_scale: pool object {pool} body_scale x U[0.8,1.2] per axis")
            near[f"v2_near{i}_{nd['asset']}_material"] = material_event(pool, 0.2, 0.4, 0.4)
            log.append(f"v2_near{i}_{nd['asset']}_material: pool object material p_original 0.2 / library 0.4 / solid 0.4")

    # near-distractor functors go right after the official library functor (which follows all target pose events);
    # table_rearrangement's library functor runs BEFORE its fork/spoon pose events officially (avoidance against the
    # previous episode's poses) -> moved after them.
    lib = next(k for k, e in events.items() if e["func"] == "replace_distractor_slots_from_library")
    anchor = spec.get("move_library_after", lib)
    out = OrderedDict()
    for k, e in events.items():
        if k == lib and anchor != lib:
            continue
        out[k] = e
        if k == anchor:
            if anchor != lib:
                out[lib] = events[lib]
                log.append(f"{lib}: moved after {anchor} (official order avoids the previous episode's fork/spoon poses)")
            out.update(near)
    assert len(out) == len(events) + len(near)
    cfg["env"]["events"] = out
    return cfg, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="bundle_data/configs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="final_v2")
    ap.add_argument("--tasks", default=",".join(SPEC))
    ap.add_argument("--no-scale", action="store_true", help="ablation: drop target scale events")
    ap.add_argument("--no-near", action="store_true", help="ablation: drop the near-target distractor slots")
    a = ap.parse_args()
    for task in a.tasks.split(","):
        src = json.load(open(os.path.join(a.src, task, "random", "gym_config.json")), object_pairs_hook=OrderedDict)
        spec = dict(SPEC[task])
        if a.no_scale: spec["scale"] = {}
        if a.no_near: spec["near"] = []
        cfg, log = make_profile(task, src, spec)
        d = os.path.join(a.out, task, a.profile); os.makedirs(d, exist_ok=True)
        json.dump(cfg, open(os.path.join(d, "gym_config.json"), "w"), indent=2)
        json.dump({"task": task, "profile": a.profile, "base": "organizers' configs/<task>/random/gym_config.json (bundle_data)",
                   "generator": "make_v2_profiles.py", "spec": SPEC[task], "changes": log},
                  open(os.path.join(d, "v2_spec.json"), "w"), indent=1, ensure_ascii=False)
        print(f"== {task}"); [print("  " + l) for l in log]


if __name__ == "__main__":
    main()
