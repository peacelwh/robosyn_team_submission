"""Unit tests for the finals runtime guards (policy/robosyn_team/runtime_guards.py + pi05_runtime.eval).

Run from the package root (the directory that contains policy/):
    python -m unittest discover -s tests -v
Only numpy is required: torch and the official policy.inference_timing module are stubbed when absent.
ROBOSYN_ORIG_RUNTIME=<path to the previous pi05_runtime.py> additionally checks that the new eval() sends
exactly the same commands as the previous one when usr_args.runtime is not set.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if importlib.util.find_spec("torch") is None:          # numpy-only machines
    torch_stub = types.ModuleType("torch")
    torch_stub.Tensor = type("Tensor", (), {})
    sys.modules["torch"] = torch_stub
timing = types.ModuleType("policy.inference_timing")
timing.start_inference = lambda device: 0.0
timing.finish_inference = lambda started, times, device: times.append(0.0)
sys.modules["policy.inference_timing"] = timing

from policy.robosyn_team import pi05_runtime as rt                      # noqa: E402
from policy.robosyn_team.runtime_guards import ARM_DIMS, GRIPPER_DIMS, RuntimeGuard  # noqa: E402


# ---------------------------------------------------------------------------------------------- fakes
class FakeEnv:
    """Joint-position env: the measured state lags the command by ``lag`` (first-order tracking)."""

    def __init__(self, q0, lag=0.0, success_at=None, max_steps=10_000):
        self.q = np.asarray(q0, np.float32).copy()
        self.lag, self.success_at, self.max_steps = lag, success_at, max_steps
        self.sent = []
        self.unwrapped = types.SimpleNamespace(single_action_space=types.SimpleNamespace(shape=(14,)), device="cpu")

    def obs(self):
        img = np.zeros((4, 4, 3), np.uint8)
        return {"sensor": {c: {"color": img} for c in ("cam_high", "cam_right_wrist", "cam_left_wrist")},
                "robot": {"qpos": self.q.copy()}}

    def step(self, action):
        a = np.asarray(action, np.float32).reshape(-1)
        self.sent.append(a.copy())
        self.q = self.q + (1.0 - self.lag) * (a - self.q)
        n = len(self.sent)
        return self.obs(), 0.0, False, n >= self.max_steps, {"elapsed_steps": np.array(n)}

    def get_wrapper_attr(self, name):
        assert name == "is_task_success"
        return lambda: self.success_at is not None and len(self.sent) >= self.success_at


class FakeModel:
    """Stands in for PI05Model: chunks come from ``chunk_fn(call_index, state)``."""

    def __init__(self, chunk_fn, pi0_step=50, speed=1.0, watchdog=None, runtime=None):
        self.chunk_fn, self.pi0_step, self.speed = chunk_fn, pi0_step, speed
        self.pytorch_device = "cpu"
        self.watchdog = rt.Watchdog(**watchdog) if watchdog else None
        self.guard = RuntimeGuard(**runtime) if runtime else None
        self.observation_window = None
        self.calls = 0

    def set_language(self, instruction):
        pass

    def update_observation_window(self, images, state):
        self.observation_window = {"state": np.asarray(state, np.float32)}

    def get_action(self):
        self.calls += 1
        return self.chunk_fn(self.calls - 1, self.observation_window["state"])

    def reset(self):
        self.observation_window = None
        if self.watchdog is not None:
            self.watchdog.reset()
        if self.guard is not None:
            self.guard.reset()


def run_episode(module, env, model, max_steps):
    obs = env.obs()
    while len(env.sent) < max_steps:
        obs, info, truncated, _ = module.eval(env, model, obs)
        if env.get_wrapper_attr("is_task_success")() or rt._as_done(truncated):
            break
    return np.stack(env.sent)


def drifting_chunks(rate=0.01, horizon=50, seed=0):
    """Delta-style policy: every chunk starts at the measured state and moves the arm joints at ``rate``."""
    rng = np.random.default_rng(seed)

    def fn(call, state):
        direction = rng.choice([-1.0, 1.0], size=14)
        steps = np.arange(1, horizon + 1, dtype=np.float32)[:, None]
        chunk = np.repeat(state[None], horizon, 0) + rate * steps * direction[None]
        chunk[:, GRIPPER_DIMS] = 1.0 if call % 4 < 2 else 0.0
        return chunk.astype(np.float32)
    return fn


def path_then_stall(n_move=120, rate=0.01):
    """Moves for n_move commands, then the policy keeps predicting the same pose forever."""
    def fn(call, state):
        out = []
        for i in range(50):
            t = call * 50 + i
            q = np.zeros(14, np.float32)
            q[ARM_DIMS] = rate * min(t + 1, n_move)
            q[GRIPPER_DIMS] = 1.0
            out.append(q)
        return np.stack(out)
    return fn


# ---------------------------------------------------------------------------------------------- tests
class ResampleTest(unittest.TestCase):
    def test_speed_one_is_identity(self):
        chunk = np.random.default_rng(0).normal(size=(50, 14)).astype(np.float32)
        np.testing.assert_array_equal(rt.resample_chunk(chunk, 1.0), chunk)

    def test_human_pace_1_25(self):
        # a 50-step chunk on the ts2 timebase (0.08 s of demo per step) becomes 40 commands at 10 Hz
        chunk = np.repeat(np.arange(50, dtype=np.float32)[:, None], 14, 1)
        out = rt.resample_chunk(chunk, 1.25)
        self.assertEqual(out.shape, (40, 14))
        np.testing.assert_allclose(out[:, 0], 1.25 * np.arange(40), atol=1e-5)

    def test_speed_1_5_and_endpoints(self):
        chunk = np.repeat(np.arange(50, dtype=np.float32)[:, None] ** 2, 14, 1)
        out = rt.resample_chunk(chunk, 1.5)
        self.assertEqual(len(out), 33)                         # t = 0, 1.5, ..., 48
        self.assertEqual(out[0, 0], 0.0)
        np.testing.assert_allclose(out[1, 0], 0.5 * (1 + 4))   # linear between steps 1 and 2
        self.assertLessEqual(out[-1, 0], chunk[-1, 0])

    def test_speed_2_takes_every_other(self):
        chunk = np.random.default_rng(1).normal(size=(50, 14)).astype(np.float32)
        np.testing.assert_allclose(rt.resample_chunk(chunk, 2.0), chunk[::2], atol=1e-6)


class LimiterTest(unittest.TestCase):
    def test_off_is_identity(self):
        guard = RuntimeGuard()
        chunk = np.random.default_rng(0).normal(size=(50, 14)).astype(np.float32)
        np.testing.assert_array_equal(guard.prepare(chunk, np.zeros(14)), chunk)

    def test_caps_each_step_and_catches_up(self):
        guard = RuntimeGuard(max_joint_step=0.15)
        chunk = np.zeros((20, 14), np.float32)
        chunk[:, 1] = 0.5                                      # 0.5 rad jump on the first command
        out = guard.prepare(chunk, np.zeros(14))
        steps = np.abs(np.diff(np.vstack([np.zeros(14), out]), axis=0))
        self.assertLessEqual(steps[:, ARM_DIMS].max(), 0.15 + 1e-6)
        np.testing.assert_allclose(out[:4, 1], [0.15, 0.30, 0.45, 0.5], atol=1e-6)
        np.testing.assert_allclose(out[4:, 1], 0.5)
        self.assertEqual(guard.stats["limited_steps"], 3)

    def test_limits_steps_not_joint_values(self):
        # J5/J6 beyond the simulation URDF limits must pass unchanged (FAQ Q21: real limits apply)
        guard = RuntimeGuard(max_joint_step=0.15, seam_steps=5)
        state = np.zeros(14, np.float32)
        state[[4, 5, 11, 12]] = [1.3, 2.6, 1.25, -2.37]
        chunk = np.repeat(state[None], 30, 0)
        chunk[:, 5] += np.linspace(0.0, 0.2, 30)               # J6 keeps rising past 2.6 rad
        out = guard.prepare(chunk, state)
        np.testing.assert_allclose(out, chunk, atol=1e-6)
        self.assertGreater(out[:, 5].max(), 2.79)

    def test_grippers_free_on_first_step_then_limited(self):
        guard = RuntimeGuard(max_joint_step=0.1, max_gripper_step=0.2)
        chunk = np.zeros((3, 14), np.float32)
        chunk[:, GRIPPER_DIMS] = [[0.9, 0.9], [0.0, 0.0], [0.0, 0.0]]
        state = np.zeros(14, np.float32)                       # gripper state scale may differ from command
        out = guard.prepare(chunk, state)
        np.testing.assert_allclose(out[:, 6], [0.9, 0.7, 0.5])


class JointLimitTest(unittest.TestCase):
    L = 2.7838          # a symmetric limit for these unit tests (the finals values come from the URDF, see the manifest test)

    def test_off_by_default(self):
        guard = RuntimeGuard(max_joint_step=0.15)
        self.assertFalse(np.isfinite(guard.joint_hi).any() or np.isfinite(guard.joint_lo).any())
        chunk = np.full((5, 14), 3.0, np.float32)
        np.testing.assert_array_equal(guard.prepare(chunk, np.full(14, 3.0, np.float32)), chunk)
        self.assertEqual(guard.stats["clipped_steps"], 0)

    def test_clips_named_joints_on_both_arms_only(self):
        guard = RuntimeGuard(joint_limits=dict(wrist_angle=self.L, wrist_rotate=self.L))
        chunk = np.zeros((4, 14), np.float32)
        chunk[:, [4, 5, 11, 12]] = [[2.0, 2.9, -2.9, 2.767], [2.0, 2.78, -2.79, 2.80],
                                    [0.0, -3.0, 3.0, 2.7838], [1.0, 1.0, 1.0, 1.0]]
        chunk[:, [0, 3, 6, 7]] = 3.0                            # other dims are never touched
        out = guard.prepare(chunk, np.zeros(14))
        L = self.L
        np.testing.assert_allclose(out[:, [4, 5, 11, 12]], [[2.0, L, -L, 2.767], [2.0, 2.78, -L, L],
                                                            [0.0, -L, L, L], [1.0, 1.0, 1.0, 1.0]], atol=1e-6)
        np.testing.assert_array_equal(out[:, [0, 3, 6, 7]], 3.0)
        self.assertEqual(guard.stats["clipped_steps"], 3)
        self.assertAlmostEqual(guard.stats["clip_max"], 3.0 - L, places=4)

    def test_released_demo_range_passes(self):
        # values inside the limits pass untouched (here the released demos' extremes against a wide limit)
        guard = RuntimeGuard(max_joint_step=0.15, seam_steps=5,
                             joint_limits=dict(wrist_angle=self.L, wrist_rotate=self.L))
        state = np.zeros(14, np.float32)
        state[[4, 5, 11, 12]] = [1.306, 2.623, -1.215, 2.767]
        chunk = np.repeat(state[None], 10, 0)
        np.testing.assert_allclose(guard.prepare(chunk, state), chunk, atol=1e-6)
        self.assertEqual(guard.stats["clipped_steps"], 0)

    def test_step_limit_still_holds_after_clipping(self):
        guard = RuntimeGuard(max_joint_step=0.15, joint_limits=dict(wrist_rotate=self.L))
        state = np.zeros(14, np.float32)
        state[12] = 2.70
        chunk = np.repeat(state[None], 10, 0)
        chunk[:, 12] = 2.70 + 0.1 * np.arange(1, 11)             # climbs to 3.7 rad
        out = guard.prepare(chunk, state)
        steps = np.abs(np.diff(np.vstack([state, out]), axis=0))
        self.assertLessEqual(steps[:, ARM_DIMS].max(), 0.15 + 1e-6)
        np.testing.assert_allclose(out[:, 12], self.L, atol=1e-6)   # pinned at the limit
        self.assertEqual(guard.stats["clipped_steps"], 10)

    def test_index_and_pair_forms(self):
        guard = RuntimeGuard(joint_limits={"12": [-2.0, 2.5], 5: 1.0})
        chunk = np.zeros((1, 14), np.float32)
        chunk[0, [5, 12]] = [-4.0, 4.0]
        np.testing.assert_allclose(guard.prepare(chunk, np.zeros(14))[0, [5, 12]], [-1.0, 2.5])
        chunk[0, 12] = -4.0
        np.testing.assert_allclose(guard.prepare(chunk, np.zeros(14))[0, 12], -2.0)

    def test_bad_specs_fail_loudly(self):
        for bad in ({"elbow_roll": 1.0}, {"14": 1.0}, {"wrist_rotate": 0.0}, {"wrist_rotate": [2.0, 1.0]},
                    {"wrist_rotate": [1.0]}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                RuntimeGuard(joint_limits=bad)


class SeamTest(unittest.TestCase):
    def test_jump_spread_over_seam_steps(self):
        guard = RuntimeGuard(seam_steps=4)
        guard.record(np.zeros(14, np.float32))                 # last command sent: all zeros
        chunk = np.full((10, 14), 0.1, np.float32)
        chunk[:, GRIPPER_DIMS] = 1.0
        out = guard.prepare(chunk, np.full(14, 0.05))
        np.testing.assert_allclose(out[:5, 0], [0.02, 0.04, 0.06, 0.08, 0.1], atol=1e-6)
        np.testing.assert_allclose(out[5:, 0], 0.1)
        np.testing.assert_array_equal(out[:, GRIPPER_DIMS], 1.0)   # grippers untouched (seam_dims=arm)
        self.assertAlmostEqual(guard.stats["seam_jump_max"], 0.1, places=4)

    def test_increments_keep_their_shape(self):
        guard = RuntimeGuard(seam_steps=5)
        guard.record(np.zeros(14, np.float32))
        chunk = 0.2 + 0.01 * np.arange(20, dtype=np.float32)[:, None] * np.ones((1, 14), np.float32)
        out = guard.prepare(chunk, None)
        inc = np.diff(np.vstack([np.zeros(14), out]), axis=0)[:, 0]
        np.testing.assert_allclose(inc[:6], 0.2 / 6 + np.r_[0.0, [0.01] * 5], atol=1e-6)
        np.testing.assert_allclose(inc[6:], 0.01, atol=1e-6)

    def test_first_chunk_blends_from_measured_state(self):
        guard = RuntimeGuard(seam_steps=3)
        out = guard.prepare(np.full((5, 14), 0.4, np.float32), np.zeros(14))
        np.testing.assert_allclose(out[:4, 1], [0.1, 0.2, 0.3, 0.4], atol=1e-6)


def feed(guard, commands):
    plan = None
    for c in commands:
        guard.record(c)
        plan = guard.check_stall()
        if plan is not None:
            return plan
    return plan


def moving_then_still(n_move=100, n_still=60, rate=0.01, grip=None):
    cmds = []
    for t in range(n_move + n_still):
        q = np.zeros(14, np.float32)
        q[ARM_DIMS] = rate * min(t + 1, n_move)
        q[GRIPPER_DIMS] = 1.0 if grip is None else grip(t)
        cmds.append(q)
    return cmds


class StallTest(unittest.TestCase):
    STALL = dict(steps=50, eps=0.01, backoff=40, stride=2, max_retries=2, min_motion=0.2, release_guard=30)

    def test_triggers_after_window_and_goes_back_along_path(self):
        guard = RuntimeGuard(stall=self.STALL)
        cmds = moving_then_still(rate=0.02)
        plan = None
        for i, c in enumerate(cmds):
            guard.record(c)
            plan = guard.check_stall()
            if plan is not None:
                break
        self.assertIsNotNone(plan)
        # the pose stops changing at index 99; the first 50-command window without motion is 99..148
        self.assertEqual(i, 148)
        plan = np.stack(plan)
        self.assertEqual(len(plan), 20)                        # 40 commands back, every 2nd
        self.assertTrue(np.all(np.diff(plan[:, 0]) < 0))       # monotonically back along the path
        np.testing.assert_allclose(plan[-1, 0], 0.02 * 60, atol=1e-6)    # command index 59
        np.testing.assert_array_equal(plan[:, GRIPPER_DIMS], 1.0)

    def test_no_trigger_while_moving_slowly(self):
        guard = RuntimeGuard(stall=self.STALL)
        self.assertIsNone(feed(guard, moving_then_still(n_move=300, n_still=0, rate=0.0003)))

    def test_no_trigger_without_motion(self):
        guard = RuntimeGuard(stall=self.STALL)
        self.assertIsNone(feed(guard, [np.zeros(14, np.float32)] * 200))
        self.assertEqual(guard.stats["recoveries"], 0)
        self.assertEqual(guard.stats["events"][0][0], "stall_no_motion")

    def test_holds_after_a_release(self):
        # gripper closed from command 60 to 90 then reopened: the arm then stops (task probably done)
        grip = lambda t: 0.0 if 60 <= t < 95 else 1.0   # noqa: E731
        guard = RuntimeGuard(stall=self.STALL)
        self.assertIsNone(feed(guard, moving_then_still(grip=grip, n_still=200)))
        self.assertTrue(guard.idle)
        self.assertEqual(guard.stats["holds"], 1)

    def test_release_long_before_the_stall_does_not_hold(self):
        grip = lambda t: 0.0 if 10 <= t < 20 else 1.0   # noqa: E731
        guard = RuntimeGuard(stall=self.STALL)
        self.assertIsNotNone(feed(guard, moving_then_still(grip=grip)))

    def test_gripper_moving_is_not_a_stall(self):
        grip = lambda t: 0.5 + 0.5 * np.sin(t / 5.0)    # noqa: E731
        guard = RuntimeGuard(stall=dict(self.STALL, release_guard=0))
        self.assertIsNone(feed(guard, moving_then_still(grip=grip, n_still=100)))

    def test_budget_blocks_late_recovery(self):
        guard = RuntimeGuard(stall=self.STALL, step_budget=200, min_attempt=60)
        self.assertIsNone(feed(guard, moving_then_still()))     # 149 + 20 + 60 > 200
        self.assertEqual(guard.stats["budget_denied"], 1)
        guard = RuntimeGuard(stall=self.STALL, step_budget=230, min_attempt=60)
        self.assertIsNotNone(feed(guard, moving_then_still()))  # 149 + 20 + 60 <= 230

    def test_max_retries_and_no_undo_of_previous_recovery(self):
        guard = RuntimeGuard(stall=dict(self.STALL, max_retries=1))
        plan = feed(guard, moving_then_still())
        self.assertIsNotNone(plan)
        floor = guard.floor
        for c in plan:
            guard.record(c)
        self.assertEqual(floor, guard.steps)
        still = [plan[-1].copy()] * 120
        self.assertIsNone(feed(guard, still))
        self.assertTrue(guard.idle)
        self.assertEqual(guard.stats["events"][-1][0], "max_retries")

    def test_reset_clears_episode(self):
        guard = RuntimeGuard(stall=self.STALL)
        feed(guard, moving_then_still())
        guard.reset()
        self.assertEqual((guard.steps, guard.retries, guard.idle, len(guard.window)), (0, 0, False, 0))

    def test_unknown_keys_fail_loudly(self):
        with self.assertRaises(ValueError):
            RuntimeGuard(stall=dict(steps=50, eps_typo=0.1))
        with self.assertRaises(TypeError):
            RuntimeGuard(max_joint_stp=0.1)


class EvalIntegrationTest(unittest.TestCase):
    def setUp(self):
        self._format = rt.format_action
        rt.format_action = lambda action, env: np.asarray(action, np.float32)

    def tearDown(self):
        rt.format_action = self._format

    def test_without_runtime_sends_the_resampled_chunks(self):
        env = FakeEnv(np.zeros(14), lag=0.0)
        model = FakeModel(drifting_chunks(), speed=1.25)
        sent = run_episode(rt, env, model, 200)
        first = rt.resample_chunk(drifting_chunks()(0, np.zeros(14, np.float32))[:50], 1.25)
        np.testing.assert_array_equal(sent[:40], first)
        self.assertIsNone(model.guard)

    def test_guard_counts_steps_and_smooths_seams(self):
        runtime = dict(step_budget=400, seam_steps=5, max_joint_step=0.15)
        env = FakeEnv(np.zeros(14), lag=0.5)                  # the measured state trails the command
        model = FakeModel(drifting_chunks(rate=0.02), speed=1.5, runtime=runtime)
        sent = run_episode(rt, env, model, 400)
        self.assertEqual(model.guard.steps, len(sent))
        steps = np.abs(np.diff(sent, axis=0))[:, ARM_DIMS]
        self.assertLessEqual(steps.max(), 0.15 + 1e-6)
        # same policy without the guard: the seams jump backwards by the tracking lag
        env2 = FakeEnv(np.zeros(14), lag=0.5)
        raw = run_episode(rt, env2, FakeModel(drifting_chunks(rate=0.02), speed=1.5), 400)
        self.assertGreater(np.abs(np.diff(raw, axis=0))[:, ARM_DIMS].max(), steps.max())

    def test_stall_recovery_is_executed_and_success_stops_it(self):
        runtime = dict(step_budget=1000, stall=dict(steps=50, eps=0.01, backoff=40, stride=2, max_retries=1,
                                                    min_motion=0.2, release_guard=0))
        env = FakeEnv(np.zeros(14), lag=0.0)
        model = FakeModel(path_then_stall(), runtime=runtime)
        sent = run_episode(rt, env, model, 400)
        self.assertEqual(model.guard.stats["recoveries"], 1)
        rec = [e for e in model.guard.stats["events"] if e[0] == "stall_rewind"][0]
        step_at, n_plan = rec[1], rec[2]
        back = sent[step_at:step_at + n_plan, 0]
        self.assertTrue(np.all(np.diff(back) < 0))            # executed motion goes back along the path
        env = FakeEnv(np.zeros(14), lag=0.0, success_at=130)
        model = FakeModel(path_then_stall(), runtime=runtime)
        sent = run_episode(rt, env, model, 400)
        self.assertEqual(len(sent), 130)
        self.assertEqual(model.guard.stats["recoveries"], 0)

    def test_seam_zero_matches_plain_until_first_event(self):
        """seam_steps 0 and a limit that never binds: the plain runtime's commands, bit for bit, up to the first stall."""
        runtime = dict(step_budget=1000, min_attempt=60, seam_steps=0, max_joint_step=0.15,
                       stall=dict(steps=50, eps=0.01, backoff=40, stride=2, max_retries=2, min_motion=0.2,
                                  release_guard=30))
        for make, lag in ((path_then_stall, 0.3), (lambda: drifting_chunks(seed=5), 0.3)):
            plain = run_episode(rt, FakeEnv(np.zeros(14), lag=lag), FakeModel(make()), 400)
            model = FakeModel(make(), runtime=runtime)
            guarded = run_episode(rt, FakeEnv(np.zeros(14), lag=lag), model, 400)
            first = min([e[1] for e in model.guard.stats["events"]] or [len(guarded)])
            self.assertGreater(first, 100)
            np.testing.assert_array_equal(plain[:first], guarded[:first])

    def test_deadline_watchdog_respects_budget(self):
        wd = dict(retry_at=120, rewind_to=60, rewind_stride=4, max_retries=4, stall_eps=0)
        env = FakeEnv(np.zeros(14))
        model = FakeModel(drifting_chunks(), watchdog=wd, runtime=dict(step_budget=150, min_attempt=60))
        run_episode(rt, env, model, 150)
        self.assertEqual(model.watchdog.retries, 0)            # 120 + 16 + 60 > 150: no rewind started
        env = FakeEnv(np.zeros(14))
        model = FakeModel(drifting_chunks(), watchdog=wd)
        run_episode(rt, env, model, 150)
        self.assertEqual(model.watchdog.retries, 1)

    def test_rewind_cost_matches_rewind(self):
        w = rt.Watchdog(retry_at=120, rewind_to=60, rewind_stride=4)
        for i in range(133):
            w.after_step(np.full(14, i, np.float32), np.zeros(14))
        self.assertEqual(w.rewind_cost(), len(w.rewind()))


class FinalsManifestTest(unittest.TestCase):
    """tools/apply_finals_runtime.py writes per-task parameters the runtime accepts."""

    def test_generated_runtime_blocks_load(self):
        import json
        import subprocess
        import tempfile

        tasks = ["item_assembly", "manipulate_pipette", "sample_loading", "water_pouring", "handle_basket",
                 "items_handover", "drawer_open_place", "mixer_operating", "table_rearrangement", "click_bell"]
        manifest = {"schema_version": "robosyn.submission.v1", "tasks": {
            t: {"family": "pi05", "usr_args": {"pi0_step": 50, "watchdog": {"retry_at": 320}}} for t in tasks}}
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "in.json", Path(tmp) / "out.json"
            src.write_text(json.dumps(manifest))
            for extra, budget in (([], 1000), (["--sim"], None)):
                subprocess.run([sys.executable, str(ROOT / "tools/apply_finals_runtime.py"), str(src), str(out)] + extra,
                               check=True, capture_output=True)
                result = json.loads(out.read_text())["tasks"]
                for task, spec in result.items():
                    usr = spec["usr_args"]
                    self.assertNotIn("watchdog", usr)
                    guard = RuntimeGuard(**usr["runtime"])
                    self.assertIsNotNone(guard.stall)
                    self.assertTrue(np.isfinite(guard.joint_hi[ARM_DIMS]).all())           # all 12 arm joints
                    self.assertFalse(np.isfinite(guard.joint_hi[GRIPPER_DIMS]).any())
                    self.assertAlmostEqual(float(guard.joint_hi[4]), 1.30 - 0.0017, places=5)    # J5: URDF ±1.30 rad
                    self.assertAlmostEqual(float(guard.joint_lo[8]), 0.0017, places=5)           # right J2: end stop 0
                    self.assertAlmostEqual(float(guard.joint_hi[12]), 2.988 - 0.0017, places=5)  # J6: URDF ±2.988 rad
                    if budget:
                        self.assertEqual(guard.step_budget, budget)
                        self.assertIn(usr["speed"], (1.25, 1.5))
                    else:
                        self.assertEqual(usr["speed"], 1.0)


@unittest.skipUnless(os.environ.get("ROBOSYN_ORIG_RUNTIME"), "set ROBOSYN_ORIG_RUNTIME to the previous pi05_runtime.py")
class PreviousRuntimeEquivalenceTest(unittest.TestCase):
    """Without usr_args.runtime the new eval() must send exactly what the previous one sent."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("pi05_runtime_prev", os.environ["ROBOSYN_ORIG_RUNTIME"])
        self.prev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.prev)
        self._formats = (rt.format_action, self.prev.format_action)
        rt.format_action = self.prev.format_action = lambda action, env: np.asarray(action, np.float32)

    def tearDown(self):
        rt.format_action, self.prev.format_action = self._formats

    def _compare(self, speed, watchdog, lag, success_at=None, steps=1000):
        runs = []
        for module in (self.prev, rt):
            env = FakeEnv(np.zeros(14), lag=lag, success_at=success_at)
            model = FakeModel(drifting_chunks(seed=3), speed=speed, watchdog=watchdog)
            if module is self.prev and watchdog:
                model.watchdog = self.prev.Watchdog(**watchdog)
            runs.append(run_episode(module, env, model, steps))
        np.testing.assert_array_equal(runs[0], runs[1])

    def test_plain(self):
        self._compare(1.0, None, 0.0)
        self._compare(1.25, None, 0.3)

    def test_prelim_pipette_deadline_watchdog(self):
        self._compare(1.0, dict(retry_at=320, rewind_to=175, rewind_stride=4, max_retries=4, stall_eps=0), 0.2)

    def test_missed_grasp_and_stall_watchdog(self):
        self._compare(1.0, dict(grippers="6:0.15,13:0.15", closed_steps=15, stall_chunks=2, stall_eps=0.05), 0.2)

    def test_success_mid_chunk(self):
        self._compare(1.5, None, 0.1, success_at=77)


if __name__ == "__main__":
    unittest.main()
