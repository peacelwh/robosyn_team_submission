#!/usr/bin/env python3
"""Load-time self-check reference for an exported π0.5 checkpoint.

The organisers evaluate on an RTX 5090 (Blackwell, sm_120), which we cannot test on,
and JAX/XLA on sm_120 has open crash and silent-miscompilation bugs.  The submission
runtime (pi05_runtime.golden_check) therefore runs one fixed input at load time and
compares the result with a reference computed here on CPU; on a crash or a deviation
beyond the stored tolerance it falls back to CPU inference.

    # reference on CPU (writes <export>/robosyn_golden.npz and refreshes the export manifest)
    JAX_PLATFORMS=cpu upstream/policy/pi05/.venv/bin/python scripts/golden_pi05.py make exports/<name>
    # deviation of the default accelerator from the reference (for calibrating --tolerance)
    upstream/policy/pi05/.venv/bin/python scripts/golden_pi05.py check exports/<name>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"),
                str(ROOT / "submission" / "policy" / "robosyn_team"),
                str(ROOT / "upstream" / "policy" / "pi05" / "src"),
                str(ROOT / "upstream" / "policy" / "pi05" / "packages" / "openpi-client" / "src")]

import numpy as np  # noqa: E402

TRAIN_CONFIG = "pi05_base_robosynchallenge_full"


def load(export: Path):
    import pi05_runtime

    started = time.time()
    model = pi05_runtime.get_model({"train_config_name": TRAIN_CONFIG, "pi0_step": 50, "pytorch_device": "cpu"}, export)
    print(f"loaded in {time.time() - started:.0f}s on {model.jax_device}")
    return pi05_runtime, model


def make(export: Path, tolerance: float, seed: int) -> None:
    import jax

    if jax.devices()[0].platform != "cpu":
        raise SystemExit("run `make` with JAX_PLATFORMS=cpu: the reference must not depend on GPU kernels")
    os.environ["ROBOSYN_PI05_DEVICE"] = "cpu"
    runtime, model = load(export)
    from openpi.training import config as _config

    model_cfg = _config.get_config(TRAIN_CONFIG).model
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(3, 480, 640, 3), dtype=np.uint8)
    state = rng.normal(0.0, 0.1, size=(14,)).astype(np.float32)
    noise = rng.standard_normal((model_cfg.action_horizon, model_cfg.action_dim)).astype(np.float32)
    golden = {"images": images, "state": state, "prompt": np.array("Click the bell"), "noise": noise}
    started = time.time()
    actions = np.asarray(model.policy.infer(runtime.golden_observation(golden), noise=noise)["actions"], dtype=np.float32)
    print(f"reference inference {time.time() - started:.1f}s, actions {actions.shape}")
    again = np.asarray(model.policy.infer(runtime.golden_observation(golden), noise=noise)["actions"], dtype=np.float32)
    repeat = float(np.max(np.abs(again - actions)))
    print(f"CPU repeatability max |diff| = {repeat:.2e}")
    out = export / runtime.GOLDEN_FILE
    np.savez_compressed(out, **golden, actions=actions, tolerance=np.float32(tolerance),
                        reference_device=np.array("cpu"), jax_version=np.array(jax.__version__))
    manifest_path = export / "robosyn_export_manifest.json"
    if manifest_path.is_file():
        from export_pi05_checkpoint import dir_bytes, file_table

        manifest = json.loads(manifest_path.read_text())
        manifest["files"] = file_table(export)
        manifest["export_bytes"] = dir_bytes(export)
        manifest["golden_check"] = {"file": runtime.GOLDEN_FILE, "tolerance": tolerance, "reference_device": "cpu"}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"GOLDEN_WRITTEN {out} tolerance={tolerance}")


def check(export: Path) -> None:
    os.environ["ROBOSYN_PI05_DEVICE"] = "gpu"   # load on the default device without the automatic fallback
    runtime, model = load(export)
    started = time.time()
    trusted, detail = runtime.golden_check(model.policy, export)
    print(f"check on {model.jax_device} in {time.time() - started:.1f}s: {'OK' if trusted else 'FAILED'}; {detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("make", "check"))
    parser.add_argument("export", type=Path)
    # Measured max |GPU - CPU reference|: RTX 3090 0.008, H100 0.043 (right-gripper dim, last chunk step);
    # a different noise draw on the same device moves the chunk by 0.13-0.48, so 0.2 leaves margin for
    # the untested RTX 5090 while still catching broken kernels (NaN / garbage actions).
    parser.add_argument("--tolerance", type=float, default=0.2, help="max |action - reference| accepted (radians / gripper units)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    export = args.export.resolve()
    if args.mode == "make":
        make(export, args.tolerance, args.seed)
    else:
        check(export)


if __name__ == "__main__":
    main()
