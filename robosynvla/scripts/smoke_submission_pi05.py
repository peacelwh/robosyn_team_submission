#!/usr/bin/env python3
"""CPU smoke of the submission π0.5 runtime without a simulator.

Loads a checkpoint (e.g. an export from export_pi05_checkpoint.py) through
submission/policy/robosyn_team/pi05_runtime.PI05Model and runs one inference
on a native-resolution (480x640) observation, checking the action chunk shape
and finiteness.  This exercises checkpoint/asset discovery, the flat
observation keys and the model-side letterbox resize.

    JAX_PLATFORMS=cpu upstream/policy/pi05/.venv/bin/python scripts/smoke_submission_pi05.py exports/<name>
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "submission" / "policy" / "robosyn_team"),
                str(ROOT / "upstream" / "policy" / "pi05" / "src"),
                str(ROOT / "upstream" / "policy" / "pi05" / "packages" / "openpi-client" / "src")]

import numpy as np  # noqa: E402
import pi05_runtime  # noqa: E402


def main() -> int:
    checkpoint = Path(sys.argv[1]).resolve()
    started = time.time()
    model = pi05_runtime.get_model({"train_config_name": "pi05_base_robosynchallenge_full",
                                    "pi0_step": 50, "pytorch_device": "cpu"}, checkpoint)
    print(f"loaded in {time.time() - started:.0f}s")
    rng = np.random.default_rng(0)
    obs = {
        "sensor": {name: {"color": rng.integers(0, 256, size=(1, 480, 640, 4), dtype=np.uint8)}
                   for name in ("cam_high", "cam_right_wrist", "cam_left_wrist")},
        "robot": {"qpos": rng.normal(0, 0.1, size=(1, 14)).astype(np.float32)},
    }
    images, state = pi05_runtime.encode_obs(obs)
    assert all(image.shape == (480, 640, 3) and image.dtype == np.uint8 for image in images), \
        [(image.shape, image.dtype) for image in images]
    assert state.shape == (14,), state.shape
    model.set_language("Click the bell")
    model.update_observation_window(images, state)
    started = time.time()
    actions = np.asarray(model.get_action())
    print(f"inference {time.time() - started:.1f}s actions shape {actions.shape} dtype {actions.dtype}")
    assert actions.ndim == 2 and actions.shape[0] >= 50 and actions.shape[1] >= 14, actions.shape
    assert np.isfinite(actions).all()
    print("first action (14-D):", np.round(actions[0, :14], 3).tolist())
    print("SMOKE_SUBMISSION_PI05_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
