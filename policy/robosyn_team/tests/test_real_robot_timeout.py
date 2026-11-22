"""Reproduction tests for the real-robot 10-minute timeout (finals notice of 2026-11-21).

Run from the repository root, with or without pytest:

    python policy/robosyn_team/tests/test_real_robot_timeout.py

The tests drive the π0.5 execution loop (``pi05_runtime.eval``) with a stand-in policy and a stand-in
robot whose env.step costs a fixed time on a virtual clock, inside a copy of the official evaluator's
episode loop (scripts/eval_policy.py).  Nothing sleeps, no checkpoint, GPU or simulator is needed, and
torch is replaced by a small stand-in when it is not installed.

1. Reproduction.  At 0.626 s per env.step, the pace measured in the reported episode (958 commands in
   600 s), the frozen version (e252c12) keeps sending commands until the 1000-step budget, so a failing
   episode runs past 600 s.
2. Correction.  The corrected loop ends such an episode itself before 540 s, reports a failure with its
   reason and prints the per-episode timing summary.
3. Equivalence.  When time is not short, the corrected loop sends exactly the same commands as the frozen
   version, including a stall recovery, and stops at the same step on success.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
FROZEN_COMMIT = "e252c12fb56897b7c1560bc2d2aefb8f038db48f"
STEP_COST_S = 600.0 / 958.0          # pace of the reported episode
INFER_COST_S = 0.15
ACTION_DIM = 14


# ---------------------------------------------------------------------------- import set-up
def _install_stand_ins():
    try:
        import torch  # noqa: F401
    except ImportError:
        torch = types.ModuleType("torch")

        class Tensor:
            def __init__(self, array):
                self.array = np.asarray(array)

            def unsqueeze(self, dim):
                return Tensor(np.expand_dims(self.array, dim))

            def any(self):
                return Tensor(self.array.any())

            def item(self):
                return self.array.item()

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.array

        torch.Tensor = Tensor
        torch.float32 = np.float32
        torch.as_tensor = lambda data, dtype=None, device=None: Tensor(np.asarray(data, dtype=dtype))
        torch.cuda = types.SimpleNamespace(is_available=lambda: False, synchronize=lambda device=None: None)
        sys.modules["torch"] = torch
    try:
        import policy.inference_timing  # noqa: F401  (present in the official RoboSynChallenge checkout)
    except ImportError:
        timing = types.ModuleType("policy.inference_timing")
        timing.start_inference = lambda device=None: time.perf_counter()
        timing.finish_inference = lambda started, samples, device=None: samples.append(time.perf_counter() - started)
        sys.modules["policy.inference_timing"] = timing


sys.path.insert(0, str(REPO_ROOT))
_install_stand_ins()
from policy.robosyn_team import pi05_runtime  # noqa: E402
from policy.robosyn_team.episode_clock import EpisodeClock  # noqa: E402
from policy.robosyn_team.runtime_guards import RuntimeGuard  # noqa: E402

MANIFEST = json.loads((REPO_ROOT / "policy/robosyn_team/task_checkpoints.json").read_text())


def _frozen_runtime():
    """pi05_runtime.py of the frozen submission, or None outside a git checkout of this repository."""
    try:
        source = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{FROZEN_COMMIT}:policy/robosyn_team/pi05_runtime.py"],
                                check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    spec = importlib.util.spec_from_loader("policy.robosyn_team._frozen_pi05_runtime", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, "frozen_pi05_runtime.py", "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------------------- stand-ins
class VirtualTime:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t


class StandInRobot:
    """Gym-style environment: every env.step costs ``step_cost`` virtual seconds; the joints follow the
    command with a lag; the episode is truncated at ``max_steps`` commands; success after ``success_at``."""

    def __init__(self, vtime, step_cost=0.0, max_steps=1000, success_at=None):
        self.vtime, self.step_cost, self.max_steps, self.success_at = vtime, step_cost, max_steps, success_at
        self.unwrapped = types.SimpleNamespace(single_action_space=types.SimpleNamespace(shape=(ACTION_DIM,)),
                                               device="cpu")
        self._current_instruction = "test instruction"

    def reset(self):
        self.q = np.zeros(ACTION_DIM, np.float32)
        self.q[[1, 8]], self.q[[2, 9]], self.q[[6, 13]] = 0.5, -0.5, 0.5
        self.steps = 0
        self.commands = []
        return self._obs(), {"elapsed_steps": np.array(0)}

    def _obs(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        return {"sensor": {k: {"color": frame} for k in ("cam_high", "cam_right_wrist", "cam_left_wrist")},
                "robot": {"qpos": self.q.copy()}}

    def step(self, action):
        command = np.asarray(getattr(action, "array", action), np.float32).reshape(-1)
        self.vtime.t += self.step_cost
        self.commands.append(command.copy())
        self.q = self.q + 0.6 * (command - self.q)
        self.steps += 1
        truncated = self.steps >= self.max_steps
        return self._obs(), 0.0, False, truncated, {"elapsed_steps": np.array(self.steps)}

    def is_task_success(self):
        return self.success_at is not None and self.steps >= self.success_at

    def get_wrapper_attr(self, name):
        return getattr(self, name)


class StandInPolicy:
    """Deterministic chunks anchored to the measured state; chunks 4 to 6 hold still (a stall)."""

    def __init__(self, task, vtime, clock=None):
        args = MANIFEST["tasks"][task]["usr_args"]
        runtime = {k: v for k, v in args["runtime"].items() if k != "episode_seconds"}
        self.guard = RuntimeGuard(**runtime)
        self.watchdog = None
        self.pi0_step = int(args["pi0_step"])
        self.speed = float(args["speed"])
        self.pytorch_device = "cpu"
        self.vtime = vtime
        if clock is not None:
            self.clock = clock
        self.observation_window = None
        self.calls = 0
        self._last_info = None

    def set_language(self, instruction):
        self.instruction = instruction

    def update_observation_window(self, images, state):
        self.observation_window = {"state": np.asarray(state, np.float32)}

    def get_action(self):
        self.vtime.t += INFER_COST_S
        self.calls += 1
        s = self.observation_window["state"]
        if self.calls in (4, 5, 6):
            return np.repeat(s[None], 50, 0)
        i = np.arange(50, dtype=np.float32)[:, None]
        wave = 0.25 * np.sin(0.04 * (i + 50 * self.calls) + 0.3 * np.arange(ACTION_DIM)[None])
        chunk = s[None] + wave - wave[:1]
        chunk[:, [6, 13]] = 0.5 + 0.4 * np.sin(0.02 * (i + 50 * self.calls))
        return chunk.astype(np.float32)

    def reset(self):
        self.observation_window = None
        self._last_info = None
        self.guard.reset()
        clock = getattr(self, "clock", None)
        if clock is not None:
            clock.start_episode()


def run_episode(runtime_module, task, step_cost, budget_s=None, success_at=None, max_steps=1000):
    """One episode through a copy of the official evaluator loop (scripts/eval_policy.py)."""
    vtime = VirtualTime()
    clock = EpisodeClock(budget_s=budget_s, clock=vtime.now) if budget_s is not None else None
    env = StandInRobot(vtime, step_cost=step_cost, max_steps=max_steps, success_at=success_at)
    model = StandInPolicy(task, vtime, clock)
    obs, info = env.reset()
    runtime_module.reset_model(model)
    env_steps, success, truncated = 0, False, False
    while env_steps < max_steps:
        obs, info, truncated, _times = runtime_module.eval(env, model, obs)
        env_steps = int(info["elapsed_steps"].item())
        done = bool(np.asarray(getattr(truncated, "array", truncated)).any())
        if not done and env.is_task_success():
            success = True
            break
        if done:
            break
    if clock is not None:
        clock.finish()
    return dict(seconds=vtime.t, commands=len(env.commands), sent=np.array(env.commands), success=success,
                truncated=bool(np.asarray(getattr(truncated, "array", truncated)).any()), env_steps=env_steps,
                summary=None if clock is None else clock.last_summary, stalls=model.guard.stats["recoveries"])


# ---------------------------------------------------------------------------- tests
def _skip(reason):
    try:
        import pytest
    except ImportError:
        print("SKIP", reason)
        return "skipped"
    pytest.skip(reason)


def test_frozen_version_reproduces_timeout():
    frozen = _frozen_runtime()
    if frozen is None:
        return _skip("frozen reproduction: not a git checkout of the submission repository")
    r = run_episode(frozen, "water_pouring", STEP_COST_S)
    print(f"frozen e252c12, water_pouring failing episode: {r['commands']} commands, {r['seconds']:.1f} s")
    assert r["commands"] >= 958 and r["seconds"] > 600.0


def test_corrected_version_stops_before_the_limit():
    for task in MANIFEST["tasks"]:
        budget = MANIFEST["tasks"][task]["usr_args"]["runtime"]["episode_seconds"]
        r = run_episode(pi05_runtime, task, STEP_COST_S, budget_s=budget)
        s = r["summary"]
        print(f"corrected, {task}: ended by the policy after {r['commands']} commands at {r['seconds']:.1f} s; "
              f"env.step {s['env_step_s']:.1f} s, first action {s['time_to_first_action_s']} s")
        assert r["truncated"] and not r["success"]
        assert r["seconds"] <= budget and s["stopped_by_policy"]
        assert s["env_steps"] == r["commands"] and abs(s["env_step_s"] - r["commands"] * STEP_COST_S) < 1e-3


def test_corrected_version_sends_the_same_commands():
    frozen = _frozen_runtime()
    if frozen is None:
        return _skip("equivalence: not a git checkout of the submission repository")
    for task in MANIFEST["tasks"]:
        for success_at in (None, 437):
            a = run_episode(frozen, task, 0.0, success_at=success_at)
            b = run_episode(pi05_runtime, task, 0.0, budget_s=540, success_at=success_at)
            assert a["commands"] == b["commands"] and np.array_equal(a["sent"], b["sent"]), task
            assert (a["success"], a["env_steps"]) == (b["success"], b["env_steps"]), task
            assert a["stalls"] == b["stalls"] >= 1, task
            assert b["summary"]["stopped_by_policy"] is None
    print("corrected = frozen command for command on all ten tasks (failing and succeeding episodes, "
          "with stall recoveries)")


def test_timing_summary_adds_up():
    r = run_episode(pi05_runtime, "click_bell", STEP_COST_S, budget_s=0, max_steps=300)
    s = r["summary"]
    parts = s["inference_s"] + s["env_step_s"] + s["success_check_s"] + s["policy_other_s"] + s["outside_policy_s"]
    assert abs(parts - s["total_s"]) < 1e-2, s
    assert s["env_steps"] == 300 and s["stopped_by_policy"] is None
    print("timing summary:", json.dumps(s))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"{'SKIP' if fn() == 'skipped' else 'PASS'} {name}")
