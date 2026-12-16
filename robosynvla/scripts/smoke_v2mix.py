#!/usr/bin/env python3
"""Smoke a merged sim repo through the OpenPI training data path of pi05_base_robosynchallenge_full: LeRobotDataset with the
action-chunk delta timestamps and video decode (create_torch_dataset), then the repack / data / Normalize / model transforms
(transform_dataset) with the given norm asset. Samples random frames from every source group (task x official / rw / wide /
fv2 / hbret, from robosyn_merge_provenance.jsonl) and checks: episode index, 3 x 480 x 640 camera frames, prompt equal to the
official episodes' prompt of the same task, a non-empty tokenized prompt, and finite float tensors after all transforms.
  .venv/bin/python scripts/smoke_v2mix.py <repo_id> <asset_id> [per_group=3] [seed=0]   (run from upstream/policy/pi05)
"""
import collections
import dataclasses
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
POLICY = P / "upstream" / "policy" / "pi05"
repo, asset = sys.argv[1], sys.argv[2]
per = int(sys.argv[3]) if len(sys.argv) > 3 else 3
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
root = P / "data" / "lerobot_dataset"
os.environ["HF_LEROBOT_HOME"] = str(root)
sys.path.insert(0, str(POLICY / "src"))
import openpi.training.config as config_lib  # noqa: E402
import openpi.training.data_loader as data_loader  # noqa: E402

cfg = config_lib.get_config("pi05_base_robosynchallenge_full")
bound = dataclasses.replace(
    cfg,
    data=dataclasses.replace(cfg.data, repo_id=repo, assets=dataclasses.replace(cfg.data.assets, asset_id=asset)),
    assets_base_dir=str(P / "runs" / "pi05" / "assets"),
    batch_size=1,
    num_workers=0,
)
data_config = bound.data.create(bound.assets_dirs, bound.model)
t0 = time.time()
raw = data_loader.create_torch_dataset(data_config, bound.model.action_horizon, bound.model)
tds = data_loader.transform_dataset(raw, data_config)
print(f"dataset {repo}: {len(raw)} frames, norm asset {asset} ({time.time() - t0:.0f}s)", flush=True)


def base(name):
    for suffix in ("_widepos", "_wide", "_rw", "_fv2", "_hbret"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def leaves(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from leaves(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from leaves(item)
    elif hasattr(value, "shape") and hasattr(value, "dtype"):
        yield np.asarray(value)


groups = collections.defaultdict(list)
start = 0
for line in open(root / repo / "robosyn_merge_provenance.jsonl"):
    r = json.loads(line)
    src = r["source"]
    kind = "official" if "/RoboSynChallenge/" in src else src.split("/lerobot_dataset/")[1].split("/")[0].replace("collected_", "")
    groups[(Path(src).name.replace("cobotmagic_Sim_", ""), kind)].append((r["episode_index"], start, r["frames"]))
    start += r["frames"]
assert start == len(raw), f"provenance covers {start} frames, dataset has {len(raw)}"

rng = random.Random(seed)
official_prompt = {}
failures = []
print(f"{'source':34s} {'kind':9s} {'ok':>5s} {'max|act|':>9s} {'max|state|':>10s} {'s/sample':>8s}")
for g in sorted(groups, key=lambda g: (g[1] != "official", g)):
    ok = 0
    amax = smax = 0.0
    dts = []
    picks = rng.sample(groups[g], min(per, len(groups[g])))
    for ep, s0, n in picks:
        fi = s0 + rng.randrange(n)
        t = time.time()
        r = raw[fi]
        item = tds[fi]
        dts.append(time.time() - t)
        task = r["task"]
        b = base(g[0])
        if g[1] == "official":
            official_prompt.setdefault(b, task)
        problems = []
        if int(r["episode_index"]) != ep:
            problems.append(f"episode {int(r['episode_index'])} != {ep}")
        for k in r:
            if k.startswith("observation.images.") and tuple(r[k].shape)[-3:] != (3, 480, 640):
                problems.append(f"{k} shape {tuple(r[k].shape)}")
        if task != official_prompt.get(b):
            problems.append(f"prompt {task!r} != official {official_prompt.get(b)!r}")
        if "tokenized_prompt_mask" in item and not np.asarray(item["tokenized_prompt_mask"]).any():
            problems.append("empty tokenized prompt")
        floats = [x for x in leaves(item) if np.issubdtype(x.dtype, np.floating)]
        if not all(np.isfinite(x).all() for x in floats):
            problems.append("non-finite tensor after transforms")
        if "actions" in item:
            amax = max(amax, float(np.abs(np.asarray(item["actions"])).max()))
        if "state" in item:
            smax = max(smax, float(np.abs(np.asarray(item["state"])).max()))
        if problems:
            failures.append((g, fi, problems))
        else:
            ok += 1
    print(f"{g[0]:34s} {g[1]:9s} {ok:>2d}/{len(picks):<2d} {amax:9.3f} {smax:10.3f} {np.mean(dts):8.2f}", flush=True)
print("transformed item keys:", sorted(item.keys()))
for g, fi, problems in failures:
    print("FAIL", g, fi, problems)
print("SMOKE_V2MIX", "OK" if not failures else f"FAILED {len(failures)}", f"groups={len(groups)}")
sys.exit(1 if failures else 0)
