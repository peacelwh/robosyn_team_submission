#!/usr/bin/env python3
"""Offline real-robot proxy metric for exported pi0.5 checkpoints (final round = real robot).

For held-out real episodes (official real data, joint14 legacy, 10 Hz; split manifest `validation`), sample every
--stride-th frame, run one inference cycle exactly like the submission runtime (pi05_runtime: same image order,
state, prompt, normalisation, chunk in the 25 Hz sim timebase), and compare the predicted chunk at t + j*0.1 s
(j = 0..K-1, linear interpolation of the 25 Hz chunk) with the real executed action at frame t + j.
Reports mean |error| (rad) over the 12 arm joints and over the 2 grippers, per task and overall, plus the
"hold" baseline (predict the current joint state for the whole horizon).

  python real_val_offline.py --export exports/<name> [--export ...] --gpu G --out reports/real_val/<tag>.json
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("ROBOSYN_ROOT", "/workspace/RoboSynVLA"))
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="append", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--split", default=str(ROOT / "data/splits/all10/real_seed1000.json"))
    ap.add_argument("--split-name", default="validation")
    ap.add_argument("--repo", default="synth/all10_real_joint14legacy")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--horizon", type=int, default=10, help="real frames compared (10 = 1 s)")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="real-demo time compression the model was trained with (ROBOSYN_REAL_TIME_SCALE): chunk index "
                         "2.5*j/scale is compared with real frame t+j")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ["ROBOSYN_JAX_GPU"] = str(args.gpu)
    sys.path.insert(0, str(ROOT / "submission/policy/robosyn_team"))
    import pi05_runtime as R                                     # imports OpenPI before JAX initialises
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = ROOT / "data/lerobot_dataset" / args.repo
    eps = json.load(open(args.split))["splits"][args.split_name]["episode_indices"]
    ds = LeRobotDataset(args.repo, root=root, episodes=eps, video_backend="pyav")
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(root / "meta/tasks.jsonl")}
    import pyarrow.parquet as pq
    # per-episode action/state arrays (cheap, no video decoding)
    acts, qpos, tidx = {}, {}, {}
    for e in eps:
        f = sorted(root.glob(f"data/*/episode_{e:06d}.parquet"))[0]
        t = pq.read_table(f).to_pandas()
        acts[e] = np.stack(t["action"].to_numpy()).astype(np.float64)
        qpos[e] = np.stack(t["observation.qpos"].to_numpy()).astype(np.float64)
        tidx[e] = int(t["task_index"].iloc[0])
    starts = ds.episode_data_index["from"].tolist()
    samples = [(e, t, int(starts[k]) + t) for k, e in enumerate(eps) for t in range(0, len(acts[e]) - args.horizon, args.stride)]
    j = np.arange(args.horizon)
    report = {"split": args.split_name, "episodes": len(eps), "samples": len(samples), "stride": args.stride,
              "horizon_frames": args.horizon, "time_scale": args.time_scale, "models": {}}

    def summarise(errs):
        out = {}
        for task in sorted(set(k for k, _, _ in errs)):
            a = np.array([x for k, x, _ in errs if k == task]); g = np.array([x for k, _, x in errs if k == task])
            out[task] = {"arm_l1": round(float(a.mean()), 4), "grip_l1": round(float(g.mean()), 4), "n": len(a)}
        a = np.array([x for _, x, _ in errs]); g = np.array([x for _, _, x in errs])
        out["ALL"] = {"arm_l1": round(float(a.mean()), 4), "grip_l1": round(float(g.mean()), 4), "n": len(a)}
        return out

    hold = []
    for e, t, _ in samples:
        gt = acts[e][t + j]; pr = np.repeat(qpos[e][t][None], args.horizon, 0)
        hold.append((tasks[tidx[e]], np.abs(gt - pr)[:, ARM].mean(), np.abs(gt - pr)[:, GRIP].mean()))
    report["models"]["hold_baseline"] = summarise(hold)
    report["samples_index"] = [[int(e), int(t)] for e, t, _ in samples]          # (episode, frame) per sample
    report["per_sample"] = {"hold_baseline": [[round(float(a), 5), round(float(g), 5)] for _, a, g in hold]}
    print("hold", report["models"]["hold_baseline"]["ALL"], flush=True)

    for exp in args.export:
        exp = Path(exp)
        model = R.get_model({"train_config_name": "pi05_base_robosynchallenge_full", "pi0_step": 50}, exp)
        errs, t0 = [], time.time()
        for n, (e, t, gi) in enumerate(samples):
            item = ds[gi]
            imgs = []
            for key in ("cam_high.color", "cam_right_wrist.color", "cam_left_wrist.color"):
                x = item[key].numpy()                                  # CHW float [0,1]
                imgs.append(np.ascontiguousarray((np.clip(x.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)))
            model.reset()
            model.set_language(tasks[tidx[e]])
            model.update_observation_window(imgs, qpos[e][t].astype(np.float32))
            chunk = np.asarray(model.get_action(), dtype=np.float64)[:, :14]   # 25 Hz timebase
            tq = j * 2.5 / args.time_scale                                 # 0.1 s = 2.5 chunk steps (at scale 1)
            pr = np.stack([np.interp(tq, np.arange(len(chunk)), chunk[:, d]) for d in range(14)], 1)
            gt = acts[e][t + j]
            errs.append((tasks[tidx[e]], np.abs(gt - pr)[:, ARM].mean(), np.abs(gt - pr)[:, GRIP].mean()))
            if n % 200 == 0:
                print(f"{exp.name} {n}/{len(samples)} {time.time() - t0:.0f}s", flush=True)
        report["models"][exp.name] = summarise(errs)
        report["per_sample"][exp.name] = [[round(float(a), 5), round(float(g), 5)] for _, a, g in errs]
        print(exp.name, report["models"][exp.name]["ALL"], flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(report, open(args.out, "w"), indent=1)
    json.dump(report, open(args.out, "w"), indent=1)
    print("REAL_VAL_DONE", args.out)


if __name__ == "__main__":
    main()
