#!/usr/bin/env python3
"""summarize_run.py <out_tag_dir> [tree]  -- success / steps from the evaluator's metrics json (+ expert plan lengths)."""
import glob, json, os, sys
out = sys.argv[1]
info = open(os.path.join(out, "info")).read().strip().splitlines()
tree = sys.argv[2] if len(sys.argv) > 2 else info[0].split("tree=")[1].split()[0]
runs = sorted(glob.glob(os.path.join(tree, "eval_result/handle_basket/expert_hb/random/*/expert/*/evaluation_metrics.json")))
log = open(os.path.join(out, "eval.log"), errors="replace").read()
metric_lines = [l for l in log.splitlines() if "Metrics file:" in l]
if not metric_lines:
    print("no metrics file line yet"); sys.exit(0)
mpath = os.path.join(tree, metric_lines[-1].split("Metrics file:")[1].strip())
print("run dir:", os.path.dirname(mpath))
if not os.path.exists(mpath):
    done = len([l for l in log.splitlines() if "] success rate:" in l])
    print(f"metrics not written yet; episodes finished so far: {done}")
    print("\n".join([l for l in log.splitlines() if "] success rate:" in l][-3:])); sys.exit(0)
m = json.load(open(mpath)); eps = m["episodes"]; s = m["summary"]
fails = [e["episode_index"] + 1 for e in eps if not e["success"]]
succ_steps = [e["action_steps"] for e in eps if e["success"]]
print(f"episodes={s['episode_count']} success={s['success_count']} ({100*s['success_rate']:.1f}%) "
      f"avg_steps(all, fail=timeout)={s['average_action_steps']:.1f} avg_steps(success only)={sum(succ_steps)/max(1,len(succ_steps)):.1f} "
      f"min/max success steps={min(succ_steps) if succ_steps else None}/{max(succ_steps) if succ_steps else None}")
print("failed episodes (1-based, official seed order):", fails)
meta_path = os.path.join(out, "expert_actions.json.meta.json")
if os.path.exists(meta_path):
    meta = json.load(open(meta_path)); plans = [v["plan_steps"] for v in meta.values()]
    print(f"expert plan length: n={len(plans)} mean={sum(plans)/len(plans):.1f} min={min(plans)} max={max(plans)} failed_plans={[k for k,v in meta.items() if v['plan_steps']==0]}")
for e in eps:
    if not e["success"]:
        print(f"  FAIL ep{e['episode_index']+1:03d} seed={e['seed']} steps={e['action_steps']}")
