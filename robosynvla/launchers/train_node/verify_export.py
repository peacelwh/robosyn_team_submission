"""Verify every file listed in an export's robosyn_export_manifest.json against its sha256 and size."""
import hashlib, json, sys
from pathlib import Path
for exp in map(Path, sys.argv[1:]):
    m = json.loads((exp / "robosyn_export_manifest.json").read_text())
    files = m["files"]
    items = files.items() if isinstance(files, dict) else ((f["path"], f) for f in files)
    bad = 0; n = 0
    for rel, info in items:
        info = info if isinstance(info, dict) else {"sha256": info}
        p = exp / rel; n += 1
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != info.get("sha256") or ("bytes" in info and p.stat().st_size != info["bytes"]):
            bad += 1; print("  MISMATCH", rel)
    unlisted = [str(q.relative_to(exp)) for q in exp.rglob("*") if q.is_file() and str(q.relative_to(exp)) not in dict(items if isinstance(files, dict) else ((f["path"], f) for f in files)) and q.name != "robosyn_export_manifest.json"]
    print(f"{exp.name}: {n} files checked, {bad} mismatches, unlisted: {unlisted[:5]}")
