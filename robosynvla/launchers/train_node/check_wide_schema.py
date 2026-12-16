"""Check every pushed wide batch: meta/info.json feature names vs the parquet column names."""
import glob, json, os
import pyarrow.parquet as pq
for d in sorted(glob.glob("/workspace/RoboSynVLA/data/synth_wide/*/*/*")):
    info = os.path.join(d, "meta", "info.json")
    if not os.path.isfile(info):
        continue
    feats = set(json.load(open(info))["features"])
    pqs = sorted(glob.glob(os.path.join(d, "data", "chunk-*", "*.parquet")))
    cols = set(pq.read_schema(pqs[0]).names) if pqs else set()
    nonvideo = {f for f in feats if not f.startswith("observation.images")}
    missing = sorted(nonvideo - cols); extra = sorted(c for c in cols - feats if not c.startswith("__"))
    print(("OK  " if not missing else "BAD ") + os.path.relpath(d, "/workspace/RoboSynVLA/data/synth_wide"),
          "| missing in parquet:", missing, "| extra in parquet:", extra[:4])
