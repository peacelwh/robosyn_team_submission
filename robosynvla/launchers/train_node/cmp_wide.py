"""Widened-range (rs_w13) expert demos vs official demos: length, action range, initial-state spread."""
import glob
import numpy as np, pyarrow.parquet as pq
root = "/workspace/RoboSynVLA/data/lerobot_dataset"
for task in ["items_handover", "table_rearrangement", "water_pouring", "click_bell"]:
    sets = {"official": sorted(glob.glob(f"{root}/RoboSynChallenge/cobotmagic_Sim_{task}/data/chunk-*/episode_*.parquet"))[:200],
            "wide": sorted(glob.glob(f"{root}/collected_wide/{task}__*/cobotmagic_Sim_{task}_wide/data/chunk-*/episode_*.parquet"))}
    print(f"== {task}")
    for name, files in sets.items():
        if not files: continue
        lens, first, acts = [], [], []
        for f in files:
            t = pq.read_table(f, columns=["action", "observation.state"])
            a = np.stack(t.column("action").to_numpy(zero_copy_only=False)); s = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False))
            lens.append(len(a)); first.append(s[0]); acts.append(a)
        A = np.concatenate(acts); F = np.stack(first)
        print(f"  {name:8s} eps={len(files):3d} len {np.mean(lens):.0f} [{min(lens)},{max(lens)}]  |action| max {np.abs(A).max():.2f}  action std mean {A.std(0).mean():.3f}  state0 std mean {F.std(0).mean():.3f}")
