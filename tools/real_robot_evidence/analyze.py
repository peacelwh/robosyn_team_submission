"""Per-attempt statistics from the evidence logs -> attempts.json (one row per attempt)."""
import json, pathlib, sys
import numpy as np
root = pathlib.Path(sys.argv[1])
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]; GRIP = [6, 13]
rows = []
for done in sorted(root.glob("ev/*/*/DONE")):
    d = done.parent
    idt = json.loads((d / "result.json").read_text())["manifest"]["identity"]
    m = json.loads((d / "metrics.json").read_text())
    ch = json.loads((d / "chunks.json").read_text())
    z = np.load(d / "traj.npz"); cmd, st, ct, stt = z["cmd"], z["state"], z["cmd_t"], z["state_t"]
    n = len(cmd)
    r = dict(task=idt["task"], attempt=idt["attempt_id"], slot=idt["slot"], setting=idt["setting"], variant=idt.get("variant"),
             platform=idt["platform"], generation=idt["endpoint_generation"], success=bool(idt["success"]), seed=idt["seed"],
             steps=n, executed_steps=m.get("executed_steps"), mode=m.get("execution_mode"), chunks=len(ch),
             stop_reason=m.get("stop_reason"), interrupted=m.get("interrupted"), end_reason=m.get("reason") or None)
    if n > 1:
        r["duration_s"] = float(stt[-1] - ct[0]) if len(stt) else float(ct[-1] - ct[0])
        per = np.diff(ct); r["period_median_s"] = float(np.median(per)); r["period_p95_s"] = float(np.percentile(per, 95))
        dcmd = np.abs(np.diff(cmd[:, ARM], axis=0)); r["max_cmd_step"] = float(dcmd.max()); r["p99_cmd_step"] = float(np.percentile(dcmd.max(1), 99))
        # stall-like idle: every arm command within 0.01 rad over a 50-command window (the watchdog's own criterion)
        idle = np.zeros(n, bool)
        if n >= 50:
            from numpy.lib.stride_tricks import sliding_window_view
            w = sliding_window_view(cmd[:, ARM], 50, axis=0)          # [n-49, 12, 50]
            spread = (w.max(-1) - w.min(-1)).max(-1)
            quiet = spread < 0.01
            for i in np.where(quiet)[0]:
                idle[i:i + 50] = True
        r["idle_fraction"] = float(idle.mean())
        moved = np.abs(cmd[:, ARM] - cmd[0, ARM]).max(1)
        nz = np.where(moved > 0.15)[0]; r["first_motion_step"] = int(nz[0]) if len(nz) else None
        r["max_excursion"] = float(moved.max())
        # slow-motion fraction: mean arm speed below 0.002 rad per step over 20 steps
        sp = dcmd.max(1); k = 20
        if len(sp) >= k:
            ma = np.convolve(sp, np.ones(k) / k, mode="valid"); r["slow_fraction"] = float((ma < 0.002).mean())
        if len(st) == n:
            err = np.abs(cmd[:, ARM] - st[:, ARM]); r["track_err_mean"] = float(err.mean()); r["track_err_p95"] = float(np.percentile(err.max(1), 95))
        # gripper commands: number of closing events per hand (drop of more than a quarter of the range)
        g = cmd[:, GRIP]; rng = np.maximum(g.max(0) - g.min(0), 1e-6); r["grip_range"] = [float(x) for x in (g.max(0) - g.min(0))]
        firsts = [int(x) for x in np.cumsum([c["steps"] for c in ch if c.get("steps")])[:-1]]      # chunk boundaries
        seams = [float(np.abs(cmd[f, ARM] - cmd[f - 1, ARM]).max()) for f in firsts if 0 < f < n]
        r["seam_jump_max"] = max(seams) if seams else None; r["seam_jump_median"] = float(np.median(seams)) if seams else None
    rt = [c["round_trip_seconds"] for c in ch if c.get("round_trip_seconds") is not None]
    inf = [c["infer_worker_ns"] / 1e9 for c in ch if c.get("infer_worker_ns")]
    r["round_trip_median_s"] = float(np.median(rt)) if rt else None; r["infer_median_s"] = float(np.median(inf)) if inf else None
    r["infer_first_s"] = inf[0] if inf else None
    r["chunk_steps"] = sorted(set(c["steps"] for c in ch if c.get("steps")))
    ad = (ch[0].get("adaptation") if ch else None) or {}
    r["adapter"] = ad.get("kind"); r["correction"] = (ad.get("correction_commit") or "")[:7] or None; r["budget"] = ad.get("episode_budget_seconds")
    r["inference_seconds_metrics"] = [float(np.median(m.get("inference_seconds") or [np.nan])), float(np.max(m.get("inference_seconds") or [np.nan]))]
    rows.append(r)
(root / "attempts.json").write_text(json.dumps(rows, indent=0))
print(len(rows), "attempts analysed")
