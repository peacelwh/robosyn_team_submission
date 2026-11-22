"""Smoke test with the real π0.5 checkpoint and a stand-in robot (needs the official checkout, the policy
environment, a GPU and the downloaded checkpoint, but no simulator):

    ROBOSYN_JAX_GPU=0 policy/pi05/.venv/bin/python policy/robosyn_team/tests/smoke_real_model.py water_pouring

Loads the task through deploy_policy.get_model exactly as the evaluator does, then runs two episodes
through the evaluator's loop on a stand-in robot whose env.step sleeps STANDIN_STEP_COST seconds:
episode 0 with the wall-clock budget off (120 commands), episode 1 with a budget of STANDIN_BUDGET
seconds, which the policy must end itself.  Both print the per-episode timing line.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_real_robot_timeout as T  # noqa: E402  (path set-up; stand-ins only for missing modules)
from policy.robosyn_team import deploy_policy  # noqa: E402

STEP_COST = float(os.environ.get("STANDIN_STEP_COST", "0.02"))
BUDGET = float(os.environ.get("STANDIN_BUDGET", "6"))


class SleepingRobot(T.StandInRobot):
    def step(self, action):
        time.sleep(STEP_COST)
        return super().step(action)


def episode(model, max_steps, budget):
    model.clock.budget_s = budget
    env = SleepingRobot(T.VirtualTime(), max_steps=max_steps)
    obs, info = env.reset()
    deploy_policy.reset_model(model)
    steps, truncated = 0, False
    while steps < max_steps:
        obs, info, truncated, times = deploy_policy.eval(env, model, obs)
        steps = int(info["elapsed_steps"].item())
        if bool(truncated):
            break
    model.clock.finish()
    return len(env.commands), bool(truncated), model.clock.last_summary


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "water_pouring"
    manifest = T.REPO_ROOT / "policy/robosyn_team/task_checkpoints.json"
    model = deploy_policy.get_model(dict(task_name=task, task_manifest=str(manifest), pytorch_device="cpu",
                                         max_steps=1000))
    # The load-time warm-up must leave the sampling RNG where the frozen version left it (one split, by the
    # self-check), so the episodes draw the same flow-matching noise as before.
    import jax
    import numpy as np

    expected = jax.random.split(jax.random.key(0))[0]
    assert np.array_equal(jax.random.key_data(model.policy._rng), jax.random.key_data(expected)), "RNG moved"
    n0, tr0, s0 = episode(model, 120, 0.0)
    assert n0 == 120 and s0["env_steps"] == 120 and s0["stopped_by_policy"] is None, s0
    assert s0["inference_calls"] >= 3 and s0["inference_s"] > 0, s0
    assert s0["time_to_first_action_s"] < 2.0, f"first inference still compiles: {s0}"
    n1, tr1, s1 = episode(model, 1000, BUDGET)
    assert tr1 and s1["stopped_by_policy"] and s1["total_s"] <= BUDGET + 1.0, s1
    print(f"SMOKE OK {task}: episode 0 sent {n0} commands; episode 1 ended by the policy after {n1} commands "
          f"at {s1['total_s']:.1f} s (budget {BUDGET:.0f} s)")


if __name__ == "__main__":
    main()
