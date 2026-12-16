import json, sys
# scene_report.py <scene.jsonl> <uid,uid> [metrics.json]
path, keys = sys.argv[1], sys.argv[2].split(',')
succ = {}
if len(sys.argv) > 3:
    try:
        m = json.load(open(sys.argv[3]))
        for e in m.get("episodes", m.get("episode_results", [])):
            succ[e["episode_index"]] = e["success"]
    except Exception as ex:
        print("metrics?", ex)
recs = {}
for l in open(path):
    r = json.loads(l); recs.setdefault(r["episode"], {})[r["step"]] = r["objects"]
for ep, st in sorted(recs.items()):
    a, b = st.get(1, {}), st.get(60, {})
    parts = []
    for k in keys:
        if k in a:
            parts.append("%s s=%s p1=%s p60=%s" % (k, a[k]["scale"], a[k]["pos"], b.get(k, {}).get("pos")))
    others = ["%s@%s" % (k.replace("distractor_pool_", "")[:22], a[k]["pos"][:2]) for k in a if k.startswith("distractor_pool")]
    print(ep, succ.get(ep, "?"), " | ".join(parts))
    print("     ", " ".join(others))
