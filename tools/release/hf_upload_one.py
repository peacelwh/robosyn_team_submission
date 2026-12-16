#!/usr/bin/env python3
"""Upload one bf16 export as a new commit of the team's HF model repo, replacing the previous export, and verify it.

    python3 -I hf_upload_one.py <repo> <commit title> <export_dir> [--dry-run]

The repo holds exactly one export at its root (_CHECKPOINT_METADATA, assets/, openpi_cache/, params/,
robosyn_export_manifest.json, robosyn_golden.npz) plus .gitattributes.  The new commit deletes every root entry of
that layout (so no stale params/ files survive) and uploads the export; older commits stay downloadable by sha.
Afterwards the file list of the new commit must equal the local one, and every file listed in
robosyn_export_manifest.json must have the same size and (for LFS files) sha256 on the Hub.  Prints the new sha.
"""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "Library/Python/3.9/lib/python/site-packages"))
from huggingface_hub import HfApi

args = [a for a in sys.argv[1:] if not a.startswith("--")]
dry = "--dry-run" in sys.argv
if len(args) != 3:
    sys.exit(__doc__)
repo, title, export = args[0], args[1], Path(args[2]).resolve()
man = json.loads((export / "robosyn_export_manifest.json").read_text())
local = sorted(str(p.relative_to(export)) for p in export.rglob("*") if p.is_file() and not p.name.startswith("."))
missing = [f for f in man["files"] if not (export / f).is_file()]
if missing:
    sys.exit(f"export incomplete, missing {missing[:5]}")
for f, meta in man["files"].items():
    if (export / f).stat().st_size != meta["bytes"]:
        sys.exit(f"size mismatch locally: {f}")
print(f"local export ok: {len(local)} files, {sum((export / f).stat().st_size for f in local) / 1e9:.2f} GB")
api = HfApi()
print("current main:", api.model_info(repo).sha)
delete = ["_CHECKPOINT_METADATA", "assets/**", "openpi_cache/**", "params/**", "robosyn_export_manifest.json", "robosyn_golden.npz"]
if dry:
    print("dry run: would upload", export, "to", repo, "with delete_patterns", delete); sys.exit(0)
info = api.upload_folder(repo_id=repo, folder_path=str(export), commit_message=title, delete_patterns=delete)
sha = info.oid
print("new commit:", sha)
remote = {f.path: f for f in api.list_repo_tree(repo, revision=sha, recursive=True) if hasattr(f, "size")}
rfiles = sorted(p for p in remote if p != ".gitattributes")
if rfiles != local:
    sys.exit(f"remote file list differs: only remote {sorted(set(rfiles) - set(local))[:5]}, only local {sorted(set(local) - set(rfiles))[:5]}")
bad = []
for f, meta in man["files"].items():
    r = remote[f]
    if r.size != meta["bytes"] or (getattr(r, "lfs", None) and r.lfs.sha256 != meta["sha256"]):
        bad.append(f)
if bad:
    sys.exit(f"remote size/sha mismatch: {bad[:5]}")
print(f"VERIFIED {repo}@{sha}: {len(rfiles)} files match the export")
