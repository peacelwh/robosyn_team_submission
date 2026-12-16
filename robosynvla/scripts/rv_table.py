import json, glob, sys
rows = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    for m, v in json.load(open(f))["models"].items():
        rows[m] = v
tasks = [t for t in rows["hold_baseline"] if t != "ALL"] + ["ALL"]
names = list(rows)
print("task".ljust(44) + "".join(m.replace("pi05_all10_", "")[:20].ljust(21) for m in names))
for t in tasks:
    cells = []
    for m in names:
        v = rows[m].get(t)
        cells.append(("%.4f/%.3f" % (v["arm_l1"], v["grip_l1"]) if v else "-").ljust(21))
    print(t[:42].ljust(44) + "".join(cells))
