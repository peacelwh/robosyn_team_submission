#!/usr/bin/env python3
"""Uniform weight averaging ("model soup") of exported π0.5 checkpoints.

Averages the parameters of several exports that were fine-tuned from the same parent
(e.g. several +10k continuations of the stage-A 30k model with different data seeds or
task weights).  Such soups usually match or beat their best ingredient and generalise
better, which matters because the official test uses unpublished randomisation ranges.

All inputs must share the same normalisation statistics (the policy's input/output
normalisation is not averaged); the soup keeps them, together with the tokenizer and
assets of the first input.  Parameters are averaged in float32 and stored as bf16,
exactly like scripts/export_pi05_checkpoint.py.

    JAX_PLATFORMS=cpu upstream/policy/pi05/.venv/bin/python scripts/soup_pi05.py \\
        exports/soup_c1_c3 exports/pi05_all10_sim_c1_40000_bf16 exports/pi05_all10_sim_c3_40000_bf16
    JAX_PLATFORMS=cpu upstream/policy/pi05/.venv/bin/python scripts/golden_pi05.py make exports/soup_c1_c3
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "upstream" / "policy" / "pi05" / "src")]


def norm_stats_text(export: Path) -> str:
    files = sorted((export / "assets").rglob("norm_stats.json"))
    if len(files) != 1:
        raise SystemExit(f"{export}: expected exactly one norm_stats.json, found {len(files)}")
    return json.dumps(json.loads(files[0].read_text()), sort_keys=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dest", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    dest = args.dest.resolve()
    inputs = [p.resolve() for p in args.inputs]
    if len(inputs) < 2:
        raise SystemExit("need at least two exports to average")
    if dest.exists():
        raise SystemExit(f"destination exists: {dest}")
    reference = norm_stats_text(inputs[0])
    for export in inputs[1:]:
        if norm_stats_text(export) != reference:
            raise SystemExit(f"{export} uses different normalisation statistics than {inputs[0]}; refusing to average")

    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp
    from openpi.models import model as _model
    from export_pi05_checkpoint import dir_bytes, file_table

    started = time.time()
    total = None
    for index, export in enumerate(inputs, 1):
        params = _model.restore_params(export / "params", dtype=jnp.float32)
        total = params if total is None else jax.tree.map(jnp.add, total, params)
        del params
        print(f"[{time.time() - started:5.0f}s] added {index}/{len(inputs)}: {export.name}", flush=True)
    soup = jax.tree.map(lambda x: (x / len(inputs)).astype(jnp.bfloat16), total)
    del total
    leaves = jax.tree.leaves(soup)
    if not all(bool(jnp.all(jnp.isfinite(x))) for x in leaves):
        raise SystemExit("averaged parameters contain non-finite values")

    dest.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(dest / "params", {"params": soup})
    shutil.copytree(inputs[0] / "assets", dest / "assets")
    if (inputs[0] / "openpi_cache").is_dir():
        shutil.copytree(inputs[0] / "openpi_cache", dest / "openpi_cache")
    if (inputs[0] / "_CHECKPOINT_METADATA").exists():
        shutil.copy2(inputs[0] / "_CHECKPOINT_METADATA", dest / "_CHECKPOINT_METADATA")
    reloaded = _model.restore_params(dest / "params", dtype=jnp.bfloat16)
    if jax.tree.structure(reloaded) != jax.tree.structure(soup):
        raise SystemExit("saved soup has a different parameter tree")

    manifest = {
        "schema_version": "robosyn.pi05_export.v1",
        "source": "uniform weight average (model soup)",
        "soup_of": [str(p) for p in inputs],
        "dtype": "bfloat16",
        "leaves": len(leaves),
        "params": int(sum(x.size for x in leaves)),
        "export_bytes": dir_bytes(dest),
        "norm_asset": str(sorted((dest / "assets").rglob("norm_stats.json"))[0].relative_to(dest / "assets").parent),
        "files": file_table(dest),
    }
    (dest / "robosyn_export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"SOUP_OK {dest} ({len(inputs)} ingredients, {time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
