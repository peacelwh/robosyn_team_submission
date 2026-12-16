"""Compare official vs collected (official random config) demos: lengths, action/state ranges."""
import glob, sys
import numpy as np, pyarrow.parquet as pq
root = "/workspace/RoboSynVLA/data/lerobot_dataset"
for task in ["item_assembly", "sample_loading", "manipulate_pipette", "drawer_open_place"]:
    sets = {"official": sorted(glob.glob(f"{root}/RoboSynChallenge/cobotmagic_Sim_{task}/data/chunk-*/episode_*.parquet"))[:200],
            "collected": sorted(glob.glob(f"{root}/collected_rw/{task}__*/cobotmagic_Sim_{task}_rw/data/chunk-*/episode_*.parquet"))}
    print(f"== {task}")
    for name, files in sets.items():
        lens, first, acts = [], [], []
        for f in files:
            t = pq.read_table(f, columns=["action", "observation.state"])
            a = np.stack(t.column("action").to_numpy(zero_copy_only=False))
            s = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False))
            lens.append(len(a)); first.append(s[0]); acts.append(a)
        A = np.concatenate(acts); F = np.stack(first)
        print(f"  {name:9s} eps={len(files):4d} len mean={np.mean(lens):.0f} min={min(lens)} max={max(lens)}")
        print(f"    action min {np.round(A.min(0),2).tolist()}")
        print(f"    action max {np.round(A.max(0),2).tolist()}")
        print(f"    state0 std {np.round(F.std(0),3).tolist()}")
