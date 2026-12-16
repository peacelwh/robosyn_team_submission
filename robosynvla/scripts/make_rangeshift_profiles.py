#!/usr/bin/env python3
"""Range-shift stress profiles from the official `random` configs (organisers: the hidden test only
changes the *ranges* of the existing randomisations, never adds new ones).

Each profile rescales every [low, high] range about its centre by a factor (per event group);
cam_high extrinsics are left untouched (kept fixed in the preliminary test).  Colours are clipped
to [0, 1], light intensity stays positive, degenerate ranges (low == high) stay fixed.
Writes config/randomization/<task>/<profile>/{gym_config.json,manifest.json}.
"""
import copy, hashlib, json, pathlib, sys

TASKS = ["click_bell", "drawer_open_place", "handle_basket", "item_assembly", "items_handover",
         "manipulate_pipette", "mixer_operating", "sample_loading", "table_rearrangement", "water_pouring"]
VISUAL = ("randomize_light", "randomize_visual_material")
POSE = ("randomize_rigid_object_pose", "randomize_entity_root_pose_group", "randomize_robot_eef_pose",
        "randomize_robot_qpos", "replace_distractor_slots_from_library")
SKIP = ("randomize_camera_extrinsics",)
# profile -> (factor for visual events, factor for pose events, factor for everything else)
PROFILES = {"rs_w13": (1.3, 1.3, 1.3), "rs_w07": (0.7, 0.7, 0.7), "rs_v15": (1.5, 1.0, 1.0), "rs_p15": (1.0, 1.5, 1.0)}

def scale_pair(lo, hi, f, key):
    if isinstance(lo, list):
        return [list(x) for x in zip(*[scale_pair(a, b, f, key) for a, b in zip(lo, hi)])]
    c, h = (lo + hi) / 2.0, (hi - lo) / 2.0
    nlo, nhi = c - f * h, c + f * h
    if "color" in key:
        nlo, nhi = max(0.0, nlo), min(1.0, nhi)
    if "intensity" in key:
        nlo = max(0.1 * lo if lo > 0 else 0.0, nlo)
    return round(nlo, 6), round(nhi, 6)

def is_pair(v):
    return isinstance(v, list) and len(v) == 2 and (
        all(isinstance(x, (int, float)) for x in v) or
        (all(isinstance(x, list) for x in v) and len(v[0]) == len(v[1]) and all(isinstance(y, (int, float)) for y in v[0] + v[1])))

def transform(params, f):
    for k, v in params.items():
        if "range" not in k.lower():
            continue
        if is_pair(v):
            lo, hi = scale_pair(v[0], v[1], f, k.lower())
            params[k] = [lo, hi]
        elif isinstance(v, list) and v and all(is_pair(x) for x in v):      # e.g. distractor position_ranges
            params[k] = [list(scale_pair(x[0], x[1], f, k.lower())) for x in v]

def main(root):
    root = pathlib.Path(root)
    for task in TASKS:
        src = root / "upstream" / "configs" / task / "random" / "gym_config.json"
        raw = src.read_bytes(); base = json.loads(raw)
        for prof, (fv, fp, fo) in PROFILES.items():
            cfg = copy.deepcopy(base)
            for name, ev in cfg["env"]["events"].items():
                func = ev.get("func", "")
                if func in SKIP or not isinstance(ev.get("params"), dict):
                    continue
                f = fv if func in VISUAL else fp if func in POSE else fo
                if f != 1.0:
                    transform(ev["params"], f)
            out = root / "config" / "randomization" / task / prof
            out.mkdir(parents=True, exist_ok=True)
            (out / "gym_config.json").write_text(json.dumps(cfg, indent=2))
            (out / "manifest.json").write_text(json.dumps({"profile": prof, "factors": {"visual": fv, "pose": fp, "other": fo},
                "source": str(src), "source_sha256": hashlib.sha256(raw).hexdigest(),
                "note": "range-shift stress test: ranges of existing official random events rescaled about their centre; cam_high extrinsics untouched"}, indent=2))
        print("wrote", task)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
