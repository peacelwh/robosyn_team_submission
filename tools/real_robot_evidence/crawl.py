"""List a Finals evidence folder (shared Drive folder) and fetch every result.json.

    python3 crawl.py <out_dir> <folders.json>

Writes index.json = [{task, attempt, result_id, evidence_id}] and results/<task>/<attempt>.json."""
import json, pathlib, re, subprocess, sys, time
# Folder ids are not part of this repository: pass a JSON file {task: drive_folder_id}.
out = pathlib.Path(sys.argv[1]); (out / "results").mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0"
def get(url, binary=False):
    for k in range(4):
        r = subprocess.run(["curl", "-sL", "-m", "60", "-A", UA, url], capture_output=True)
        if r.returncode == 0 and r.stdout:
            return r.stdout if binary else r.stdout.decode("utf-8", "replace")
        time.sleep(2 + 2 * k)
    raise RuntimeError(url)
def listing(fid):
    t = get(f"https://drive.google.com/embeddedfolderview?id={fid}")
    ids = re.findall(r'id="entry-([\w-]+)"', t); names = re.findall(r'flip-entry-title">([^<]+)<', t)
    assert len(ids) == len(names), (fid, len(ids), len(names))
    return list(zip(names, ids))
index = []
TASKS = json.loads(pathlib.Path(sys.argv[2]).read_text())
for task, tid in TASKS.items():
    eps = listing(tid)
    print(task, len(eps), flush=True)
    for attempt, eid in eps:
        files = dict(listing(eid))
        rec = dict(task=task, attempt=attempt, result_id=files.get("result.json"), evidence_id=files.get("evidence.zip"), files=sorted(files))
        index.append(rec)
        if rec["result_id"]:
            p = out / "results" / task; p.mkdir(exist_ok=True)
            f = p / f"{attempt}.json"
            if not f.exists() or f.stat().st_size < 100:
                f.write_bytes(get(f"https://drive.usercontent.google.com/download?id={rec['result_id']}&export=download&confirm=t", True))
(out / "index.json").write_text(json.dumps(index, indent=1))
print("attempts", len(index), "with result", sum(1 for r in index if r["result_id"]), "with evidence", sum(1 for r in index if r["evidence_id"]))
