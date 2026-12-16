import re, sys, collections
# plan_vs_success.py <eval.log> [max_steps]: pair "[expert_v2] episode i: planned N steps" with "Episode i+1: SUCCESS/FAIL"
txt = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="ignore").read())
mx = int(sys.argv[2]) if len(sys.argv) > 2 else 350
plans = {int(a): int(b) for a, b in re.findall(r"episode (\d+): planned (\d+) steps", txt)}
fails = set(int(a) for a in re.findall(r"episode (\d+): expert planning FAILED", txt))
res = {int(a) - 1: b for a, b in re.findall(r"Episode (\d+): (SUCCESS|FAIL)", txt)}
c = collections.Counter()
for ep, r in res.items():
    p = plans.get(ep)
    key = "planfail" if ep in fails else ("plan>%d" % mx if p and p > mx else "plan<=%d" % mx)
    c[(key, r)] += 1
print(dict(c), "plan lengths:", sorted(plans.values())[:3], "...", sorted(plans.values())[-3:])
