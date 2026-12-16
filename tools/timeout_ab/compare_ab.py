"""Pair the frozen (e252c12) and corrected (3edf870) closed-loop runs episode by episode.

    python3 compare_ab.py <dir with metrics_<variant>_<task>.json and timing_fix_<task>.jsonl>
"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
tasks = sorted({p.stem.split("_", 2)[2] for p in d.glob("metrics_fix_*.json")} |
               {p.stem.split("_", 2)[2] for p in d.glob("metrics_frozen_*.json")})
tasks = [t for t in tasks if not t.startswith("budget")]


def episodes(path):
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    eps = m.get("episode_results") or m.get("episodes") or []
    return [(e.get("seed"), bool(e.get("success")), e.get("action_steps")) for e in eps]


tot = dict(pairs=0, same=0, fix_sr=0, frozen_sr=0)
print(f"{'task':22s} {'frozen':>8s} {'fix':>8s}  same/pairs  differing episodes (seed: frozen -> fix)")
for t in tasks:
    a, b = episodes(d / f"metrics_frozen_{t}.json"), episodes(d / f"metrics_fix_{t}.json")
    if a is None or b is None:
        print(f"{t:22s} missing {'frozen' if a is None else 'fix'}")
        continue
    n = min(len(a), len(b))
    same = sum(a[i] == b[i] for i in range(n))
    diff = [f"{a[i][0]}: {int(a[i][1])}/{a[i][2]} -> {int(b[i][1])}/{b[i][2]}" for i in range(n) if a[i] != b[i]]
    sa, sb = sum(x[1] for x in a[:n]), sum(x[1] for x in b[:n])
    tot["pairs"] += n; tot["same"] += same; tot["fix_sr"] += sb; tot["frozen_sr"] += sa
    print(f"{t:22s} {sa:>3d}/{n:<4d} {sb:>3d}/{n:<4d}  {same:>2d}/{n:<2d}      {'; '.join(diff)}")
print(f"{'all':22s} {tot['frozen_sr']:>3d}/{tot['pairs']:<4d} {tot['fix_sr']:>3d}/{tot['pairs']:<4d}  "
      f"{tot['same']}/{tot['pairs']} identical (seed, success, action_steps)")

rows = []
for p in sorted(d.glob("timing_fix_*.jsonl")):
    if "budget" in p.name:
        continue
    for line in p.read_text().splitlines():
        rows.append(json.loads(line))
if rows:
    def stat(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return f"{k}: mean {sum(v) / len(v):.3f}, max {max(v):.3f}"
    print(f"\ntiming lines from the corrected runs: {len(rows)} episodes")
    for k in ("time_to_first_action_s", "inference_s", "env_step_s", "success_check_s", "policy_other_s",
              "outside_policy_s", "total_s", "env_step_mean_s"):
        print("  " + stat(k))
    per_call = [r["inference_s"] / r["inference_calls"] for r in rows if r.get("inference_calls")]
    print(f"  inference per chunk: mean {sum(per_call) / len(per_call):.3f} s; stopped_by_policy: "
          f"{sum(1 for r in rows if r.get('stopped_by_policy'))}")
for p in sorted(d.glob("timing_fix_budget_*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        print(f"\nbudget check {p.name}: episode {r['episode']} total {r['total_s']} s, env_steps {r['env_steps']}, "
              f"stopped: {r['stopped_by_policy']}")
