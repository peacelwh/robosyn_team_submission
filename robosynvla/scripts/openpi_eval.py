#!/usr/bin/env python3
"""Run the official evaluator with a compatible PI0/PI0.5 checkpoint loader.

The pinned RoboSynChallenge adapters hard-code policy/<name>/checkpoints and the
PI0.5 adapter still calls an older OpenPI create_trained_policy signature.  The
project trainer deliberately writes checkpoints under runs/, so this wrapper
installs an in-memory ``pi_model`` module that resolves the project checkpoint,
loads its exact normalization asset, and then executes the official evaluator.
No upstream source file is modified.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import runpy
import sys


def prepend(paths: list[Path]) -> None:
    for path in reversed(paths):
        value = str(path)
        if path.exists() and value not in sys.path:
            sys.path.insert(0, value)


def resolve_checkpoint(base: Path, config_name: str, model_name: str, checkpoint_id: int) -> Path:
    requested = base / config_name / model_name / str(checkpoint_id)
    if requested.is_dir():
        return requested
    # The pinned OpenPI loop runs range(0, num_train_steps) and saves its final
    # checkpoint using the zero-based loop index.  Thus a 30,000-step run may
    # be stored as 29999 even though deployment convention calls it 30000.
    zero_based = base / config_name / model_name / str(checkpoint_id - 1)
    if checkpoint_id > 0 and zero_based.is_dir():
        print(
            "ROBOSYN_CHECKPOINT_ID_RESOLVED="
            f"requested:{checkpoint_id},directory:{checkpoint_id - 1}"
        )
        return zero_based
    raise FileNotFoundError(
        f"OpenPI checkpoint not found: {requested}"
        + (f" (also checked {zero_based})" if checkpoint_id > 0 else "")
    )


def find_norm_asset(checkpoint: Path) -> tuple[str, object]:
    from openpi.training import checkpoints

    assets_root = checkpoint / "assets"
    norm_files = sorted(assets_root.rglob("norm_stats.json")) if assets_root.is_dir() else []
    if len(norm_files) != 1:
        raise ValueError(
            f"expected exactly one norm_stats.json below {assets_root}, found {len(norm_files)}"
        )
    asset_id = norm_files[0].parent.relative_to(assets_root).as_posix()
    return asset_id, checkpoints.load_norm_stats(assets_root, asset_id)


def install_pi_model(upstream: Path, policy: str, checkpoint_base: Path) -> None:
    policy_root = upstream / "policy" / policy
    module_path = policy_root / "pi_model.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"official PI model adapter is missing: {module_path}")
    spec = importlib.util.spec_from_file_location("pi_model", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "PI0"):
        raise RuntimeError(f"official adapter no longer exposes PI0: {module_path}")

    def compatible_init(
        self,
        train_config_name,
        model_name,
        checkpoint_id,
        pi0_step,
        pytorch_device="cuda",
    ):
        self.train_config_name = train_config_name
        self.model_name = model_name
        self.checkpoint_id = int(checkpoint_id)
        self.pytorch_device = pytorch_device
        remote_host = os.environ.get("ROBOSYN_OPENPI_REMOTE_HOST")
        remote_port = int(os.environ.get("ROBOSYN_OPENPI_REMOTE_PORT", "8000"))
        if remote_host:
            from openpi_client import websocket_client_policy

            self.policy = websocket_client_policy.WebsocketClientPolicy(
                host=remote_host,
                port=remote_port,
            )
            metadata = self.policy.get_server_metadata()
            served = metadata.get("robosyn_checkpoint")
            if served is not None:
                served_step = int(served["step"])
                compatible_steps = {self.checkpoint_id}
                if self.checkpoint_id > 0:
                    compatible_steps.add(self.checkpoint_id - 1)
                expected = {
                    "config": train_config_name,
                    "model": model_name,
                }
                actual = {key: served.get(key) for key in expected}
                if actual != expected or served_step not in compatible_steps:
                    raise ValueError(
                        "remote OpenPI checkpoint mismatch: "
                        f"expected={expected | {'step': self.checkpoint_id}}, "
                        f"served={served}"
                    )
            print(
                "ROBOSYN_OPENPI_REMOTE="
                f"host:{remote_host},port:{remote_port},checkpoint:{served}"
            )
        else:
            checkpoint = resolve_checkpoint(
                checkpoint_base,
                train_config_name,
                model_name,
                self.checkpoint_id,
            )
            asset_id, norm_stats = find_norm_asset(checkpoint)
            if hasattr(self, "_config_for_device"):
                config = self._config_for_device(pytorch_device)
            else:
                config = module._config.get_config(train_config_name)
            self.policy = module._policy_config.create_trained_policy(
                config,
                checkpoint,
                norm_stats=norm_stats,
                pytorch_device=pytorch_device,
            )
            print(
                "ROBOSYN_OPENPI_CHECKPOINT="
                f"path:{checkpoint},asset_id:{asset_id},device:{pytorch_device}"
            )
        self.img_size = (224, 224)
        self.observation_window = None
        self.pi0_step = int(pi0_step)

    def compatible_update_observation_window(self, img_arr, state):
        """Feed the policy the flat keys its input pipeline expects.

        ``create_trained_policy`` applies ``data_config.data_transforms``
        (EmbodiChainInputs) but not the training-time repack transform, so the
        live observation must already use the model-side names
        (``observation/image`` ...).  The official adapter's nested
        ``{"images": {...}}`` layout raises ``KeyError: 'observation/image'``.
        Ordering follows the official adapter: img_arr = [cam_high, cam_right_wrist, cam_left_wrist].
        """
        import numpy as np

        img_front, img_right, img_left = img_arr[0], img_arr[1], img_arr[2]
        self.observation_window = {
            "observation/image": np.ascontiguousarray(img_front),
            "observation/left_wrist_image": np.ascontiguousarray(img_left),
            "observation/right_wrist_image": np.ascontiguousarray(img_right),
            "observation/state": np.asarray(state, dtype=np.float32).reshape(-1),
            "prompt": self.instruction,
        }

    module.PI0.__init__ = compatible_init
    module.PI0.update_observation_window = compatible_update_observation_window
    sys.modules["pi_model"] = module


def install_robust_adapter_eval(policy: str) -> None:
    """Replace the official pi0/pi05 adapter ``eval`` with a truncation-safe copy.

    Upstream ``policy/<policy>/deploy_policy.py`` ends an action chunk with
    ``if truncated.any(): break`` but the environment returns a plain ``bool``
    on time-outs, so every timed-out episode crashes the evaluator with
    ``AttributeError: 'bool' object has no attribute 'any'``.  The logic below
    is otherwise identical (same timing boundary, same success/timeout breaks).
    """
    import importlib

    import numpy as np
    import torch

    adapter = importlib.import_module(f"policy.{policy}.deploy_policy")
    package = importlib.import_module(f"policy.{policy}")

    def as_done(value) -> bool:
        if isinstance(value, torch.Tensor):
            return bool(value.any().item())
        if isinstance(value, np.ndarray):
            return bool(value.any())
        return bool(value)

    def robust_eval(env, model, obs):
        if model.observation_window is None:
            instruction = getattr(env, "_current_instruction", None)
            model.set_language(instruction)
        inference_times_s = []
        started_at = adapter.start_inference(model.pytorch_device)
        img_arr, state = adapter.encode_obs(obs)
        model.update_observation_window(img_arr, state)
        actions = model.get_action()[: model.pi0_step]
        action_tensors = [adapter._format_env_action(action, env) for action in actions]
        adapter.finish_inference(started_at, inference_times_s, model.pytorch_device)
        final_obs = obs
        info = None
        truncated = False
        for action_tensor in action_tensors:
            final_obs, reward, terminated, truncated, info = env.step(action_tensor)
            if env.get_wrapper_attr("is_task_success")():
                break
            if as_done(truncated):
                break
            img_arr, state = adapter.encode_obs(final_obs)
            model.update_observation_window(img_arr, state)
        return final_obs, info, truncated, inference_times_s

    adapter.eval = robust_eval
    package.eval = robust_eval
    print(f"ROBOSYN_OPENPI_ADAPTER=truncation_safe_eval:{policy}")


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(
            "Usage: openpi_eval.py <upstream-root> <pi0|pi05> "
            "<checkpoint-base> <official eval arguments...>"
        )
    upstream = Path(sys.argv[1]).expanduser().resolve()
    policy = sys.argv[2]
    if policy not in {"pi0", "pi05"}:
        raise SystemExit("policy must be pi0 or pi05")
    checkpoint_base = Path(sys.argv[3]).expanduser().resolve()
    evaluator = upstream / "scripts" / "eval_policy.py"
    policy_root = upstream / "policy" / policy
    project_root = Path(__file__).resolve().parents[1]
    embodichain_root = Path(
        os.environ.get("EMBODICHAIN_ROOT", str(project_root / "EmbodiChain"))
    ).expanduser().resolve()
    prepend(
        [
            upstream,
            upstream / "policy",
            policy_root,
            policy_root / "src",
            policy_root / "packages" / "openpi-client" / "src",
            embodichain_root,
        ]
    )
    # DexSim opens --gpu_id through the CUDA driver (OptiX), so eval.sh does not
    # mask CUDA; JAX is confined to the same physical card here instead.
    jax_gpu = os.environ.get("ROBOSYN_JAX_GPU")
    if jax_gpu is not None and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        import jax

        jax.config.update("jax_cuda_visible_devices", jax_gpu)
    install_pi_model(upstream, policy, checkpoint_base)
    install_robust_adapter_eval(policy)
    sys.argv = [str(evaluator), *sys.argv[4:]]
    # The official evaluator resolves configs/<task>/<setting> and assets/
    # relative to the working directory.  eval.sh points ROBOSYN_EVAL_CWD at the
    # project overlay (upstream symlinks + project randomization profiles).
    os.chdir(os.environ.get("ROBOSYN_EVAL_CWD") or str(upstream))
    runpy.run_path(str(evaluator), run_name="__main__")


if __name__ == "__main__":
    main()
