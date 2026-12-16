#!/usr/bin/env python3
"""Export an OpenPI π0/π0.5 training checkpoint for submission / upload.

Keeps only what inference needs (params/ + assets/ + _CHECKPOINT_METADATA) and,
by default, stores the parameters as bfloat16.  This is lossless for
inference: openpi.policies.policy_config.create_trained_policy always loads
with ``restore_params(..., dtype=jnp.bfloat16)``, so float32 parameters are
cast to bf16 on load anyway.  It halves the upload (~12 GB -> ~6 GB for π0.5),
which matters because neither server can reach huggingface.co directly.

After writing, the exported params are reloaded and compared leaf by leaf with
the source loaded as bf16; any mismatch fails the export.  A sha256 manifest of
the exported files is written next to them.

The PaliGemma tokenizer is bundled under ``openpi_cache/big_vision/`` so the
submission runtime never has to fetch gs://big_vision at inference time (the
organisers do not guarantee network access).  ``--bundle-tokenizer-only`` adds it
to an existing export and refreshes the file manifest.

Run with the policy venv on CPU (does not touch GPUs):
    JAX_PLATFORMS=cpu upstream/policy/pi05/.venv/bin/python scripts/export_pi05_checkpoint.py \\
        runs/pi05/checkpoints/<config>/<model>/<step> exports/<name>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
from flax import traverse_util  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


TOKENIZER_URL = "gs://big_vision/paligemma_tokenizer.model"
TOKENIZER_RELPATH = Path("openpi_cache") / "big_vision" / "paligemma_tokenizer.model"


def bundle_tokenizer(dst: Path) -> Path:
    """Copy the (cached) PaliGemma tokenizer into the export."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream" / "policy" / "pi05" / "src"))
    from openpi.shared import download

    source = download.maybe_download(TOKENIZER_URL, gs={"token": "anon"})
    target = dst / TOKENIZER_RELPATH
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if sha256_file(source) != sha256_file(target):
        raise SystemExit(f"tokenizer copy differs from {source}")
    print(f"bundled tokenizer {source} -> {target}")
    return target


def file_table(dst: Path) -> dict:
    files = sorted(p for p in dst.rglob("*") if p.is_file() and p.name != "robosyn_export_manifest.json")
    return {str(p.relative_to(dst)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="checkpoint step dir containing params/ and assets/")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--bundle-tokenizer-only", action="store_true",
                        help="dest is an existing export: add the tokenizer and refresh its file manifest")
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.dest.resolve()
    if args.bundle_tokenizer_only:
        manifest_path = dst / "robosyn_export_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"not an export (no robosyn_export_manifest.json): {dst}")
        bundle_tokenizer(dst)
        manifest = json.loads(manifest_path.read_text())
        manifest["files"] = file_table(dst)
        manifest["export_bytes"] = dir_bytes(dst)
        manifest["tokenizer"] = str(TOKENIZER_RELPATH)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"TOKENIZER_BUNDLED {dst}")
        return 0
    if not (src / "params").is_dir() or not (src / "assets").is_dir():
        raise SystemExit(f"not an OpenPI checkpoint step dir (needs params/ and assets/): {src}")
    if dst.exists():
        raise SystemExit(f"destination exists: {dst}")
    norm = sorted((src / "assets").rglob("norm_stats.json"))
    if len(norm) != 1:
        raise SystemExit(f"expected exactly one norm_stats.json below {src / 'assets'}, found {len(norm)}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream" / "policy" / "pi05" / "src"))
    from openpi.models import model as _model

    dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    started = time.time()
    params = _model.restore_params(src / "params", dtype=dtype)
    leaves = jax.tree.leaves(params)
    n_params = sum(int(np.prod(x.shape)) for x in leaves)
    print(f"restored {len(leaves)} leaves / {n_params / 1e9:.3f} B params as {args.dtype} in {time.time() - started:.0f}s")

    dst.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(dst / "params", {"params": params})
    shutil.copytree(src / "assets", dst / "assets")
    for extra in ("_CHECKPOINT_METADATA",):
        if (src / extra).exists():
            shutil.copy2(src / extra, dst / extra)
    bundle_tokenizer(dst)

    # Verify: reload the export and compare with the source loaded as the same dtype.
    reloaded = _model.restore_params(dst / "params", dtype=dtype)
    flat_a = traverse_util.flatten_dict(params)
    flat_b = traverse_util.flatten_dict(reloaded)
    if flat_a.keys() != flat_b.keys():
        raise SystemExit("exported param tree structure differs from the source")
    mismatched = [k for k in flat_a if not np.array_equal(np.asarray(flat_a[k]), np.asarray(flat_b[k]))]
    if mismatched:
        raise SystemExit(f"{len(mismatched)} exported leaves differ from the source, e.g. {mismatched[:3]}")

    manifest = {
        "schema_version": "robosyn.pi05_export.v1",
        "source": str(src),
        "dtype": args.dtype,
        "leaves": len(leaves),
        "params": n_params,
        "source_params_bytes": dir_bytes(src / "params"),
        "export_bytes": dir_bytes(dst),
        "norm_asset": str(norm[0].relative_to(src / "assets").parent),
        "verified_leaf_equality": True,
        "tokenizer": str(TOKENIZER_RELPATH),
        "files": file_table(dst),
    }
    (dst / "robosyn_export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    print(f"EXPORT_OK {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
