"""Average the params of several OpenPI checkpoint step dirs (same config, fine-tuned from the same init) into a new
step dir that export_when_ready.sh / export_pi05_checkpoint.py can export like any training checkpoint.

  JAX_PLATFORMS=cpu python soup_pi05_params.py OUT_STEP_DIR SRC_STEP_DIR SRC_STEP_DIR [...]

- Every source must have exactly one assets/**/norm_stats.json, byte-identical across sources (same normalisation).
- Leaves are averaged in float64 and cast back to each leaf's original dtype.
- OUT/params is written as {"params": mean}, the layout export_pi05_checkpoint.py writes and restore_params reads,
  then reloaded and compared leaf by leaf. assets/ and _CHECKPOINT_METADATA are copied from the first source;
  train_state is left out (inference does not use it).
- OUT/soup_manifest.json records the sources, the norm-stats hash and how far each source is from the mean.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import orbax.checkpoint as ocp
from flax import traverse_util


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("srcs", type=Path, nargs="+")
    a = ap.parse_args()
    out, srcs = a.out.resolve(), [s.resolve() for s in a.srcs]
    if out.exists():
        raise SystemExit(f"destination exists: {out}")
    if len(srcs) < 2:
        raise SystemExit("need at least two sources")
    norms = []
    for s in srcs:
        if not (s / "params").is_dir() or not (s / "_CHECKPOINT_METADATA").is_file():
            raise SystemExit(f"not a committed checkpoint step dir: {s}")
        found = sorted((s / "assets").rglob("norm_stats.json"))
        if len(found) != 1:
            raise SystemExit(f"{s}: expected one norm_stats.json, found {len(found)}")
        norms.append((str(found[0].relative_to(s)), sha256(found[0])))
    if len(set(norms)) != 1:
        raise SystemExit(f"norm stats differ across sources: {norms}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream" / "policy" / "pi05" / "src"))
    from openpi.models import model as _model

    t0 = time.time()
    flat = []
    for s in srcs:
        flat.append(traverse_util.flatten_dict(_model.restore_params(s / "params", restore_type=np.ndarray)))
        print(f"restored {s} ({len(flat[-1])} leaves) at {time.time() - t0:.0f}s", flush=True)
    keys = sorted(flat[0])
    for s, f in zip(srcs[1:], flat[1:]):
        if sorted(f) != keys:
            raise SystemExit(f"param tree differs: {s}")
        for k in keys:
            if f[k].shape != flat[0][k].shape or f[k].dtype != flat[0][k].dtype:
                raise SystemExit(f"leaf {'/'.join(k)} differs in shape/dtype in {s}")

    mean, n_params = {}, 0
    sq_mean = 0.0
    sq_dev = [0.0] * len(srcs)
    for k in keys:
        stack = [f[k].astype(np.float64) for f in flat]
        m = sum(stack) / len(stack)
        mean[k] = m.astype(flat[0][k].dtype)
        n_params += m.size
        sq_mean += float(np.sum(m * m))
        for i, x in enumerate(stack):
            sq_dev[i] += float(np.sum((x - m) ** 2))
    rel = [float(np.sqrt(d / sq_mean)) for d in sq_dev]
    print(f"averaged {len(keys)} leaves / {n_params / 1e9:.3f} B params; relative L2 distance to mean: "
          + ", ".join(f"{r:.4g}" for r in rel), flush=True)
    del flat

    out.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(out / "params", {"params": traverse_util.unflatten_dict(mean)})
    back = traverse_util.flatten_dict(_model.restore_params(out / "params", restore_type=np.ndarray))
    bad = [k for k in keys if back[k].dtype != mean[k].dtype or not np.array_equal(back[k], mean[k])]
    if sorted(back) != keys or bad:
        raise SystemExit(f"reload mismatch in {len(bad)} leaves, e.g. {bad[:3]}")
    shutil.copytree(srcs[0] / "assets", out / "assets")
    shutil.copy2(srcs[0] / "_CHECKPOINT_METADATA", out / "_CHECKPOINT_METADATA")
    (out / "soup_manifest.json").write_text(json.dumps({
        "sources": [str(s) for s in srcs],
        "norm_stats": {"path": norms[0][0], "sha256": norms[0][1]},
        "params": n_params,
        "leaves": len(keys),
        "relative_l2_distance_to_mean": rel,
        "seconds": round(time.time() - t0),
    }, indent=2) + "\n")
    print(f"SOUP_OK {out} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
