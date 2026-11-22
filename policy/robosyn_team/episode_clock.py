"""Wall-clock accounting and an optional wall-clock budget for one real-robot evaluation episode.

The organisers stop a real-robot episode after 600 s of wall-clock time (finals notice of 2026-11-21).
That time covers the complete episode, not only network inference, so this module measures from inside
the policy where the time goes.  Fields of the per-episode summary (all seconds unless noted):

  time_to_first_action_s  episode start to the moment the first command is handed to the environment.
                          Episode start is ``reset_model``, which the evaluator calls right after env.reset.
  inference_s             synchronized policy inference, raw observation in and executable commands out.
                          This is the interval the evaluator itself records as inference time.
  env_step_s              time spent inside env.step.  It covers sending the command, its execution, the
                          robot feedback and the returned observation.  The policy cannot split these parts.
  success_check_s         time spent inside the environment's is_task_success queries.
  policy_other_s          the rest of the time inside the policy (guards and bookkeeping).
  outside_policy_s        time between two policy calls, spent in the evaluator.
  total_s                 episode start to the end of the last policy call of the episode.
  env_steps, chunks, inference_calls, success_checks   counts; env_step_mean_s and env_step_max_s.

Budget.  With ``budget_s`` > 0 the policy does not start a chunk whose projected end, the time elapsed
plus its commands at the mean env.step time measured in this episode, lies beyond ``budget_s``.  It ends
the episode as a failure with a printed reason instead of running into the organisers' limit.
"""
from __future__ import annotations

import atexit
import json
import os
import time


class EpisodeClock:
    def __init__(self, budget_s: float = 0.0, log_path: str | None = None, clock=time.perf_counter):
        self.budget_s = float(budget_s or 0.0)
        if not self.budget_s >= 0.0:
            raise ValueError(f"episode_seconds must be >= 0: {budget_s!r}")
        self.log_path = log_path if log_path is not None else os.environ.get("ROBOSYN_TIMING_LOG")
        self.now = clock
        self.episode = -1
        self.open = False
        self.last_summary = None
        atexit.register(self.finish)

    # ------------------------------------------------------------------ episode boundaries
    def start_episode(self):
        self.finish()                       # an episode the policy did not see end is reported here
        self.episode += 1
        self.open = True
        self.t0 = self.now()
        self.first_action = None
        self.sums = dict(inference=0.0, env_step=0.0, success_check=0.0, policy=0.0, outside=0.0)
        self.counts = dict(env_steps=0, chunks=0, inference_calls=0, success_checks=0)
        self.step_max = 0.0
        self.call_start = None
        self.last_return = None
        self.ended = False
        self.stop_reason = None

    def enter(self):
        """Start of a policy call (deploy_policy.eval)."""
        if not self.open:
            self.start_episode()
        now = self.now()
        if self.last_return is not None:
            self.sums["outside"] += now - self.last_return
        self.call_start = now

    def leave(self):
        """End of a policy call.  Reports the episode once the policy has seen it end."""
        now = self.now()
        if self.call_start is not None:
            self.sums["policy"] += now - self.call_start
        self.call_start = None
        self.last_return = now
        if self.ended:
            self.finish()

    # ------------------------------------------------------------------ measurements
    def inference(self, seconds: float, commands: int):
        self.sums["inference"] += float(seconds)
        self.counts["inference_calls"] += 1
        self.counts["chunks"] += 1 if commands else 0

    def before_command(self) -> float:
        t = self.now()
        if self.first_action is None:
            self.first_action = t - self.t0
        return t

    def after_command(self, started: float):
        d = self.now() - started
        self.sums["env_step"] += d
        self.counts["env_steps"] += 1
        self.step_max = max(self.step_max, d)

    def before_check(self) -> float:
        return self.now()

    def after_check(self, started: float):
        self.sums["success_check"] += self.now() - started
        self.counts["success_checks"] += 1

    # ------------------------------------------------------------------ budget
    def step_mean(self) -> float:
        n = self.counts["env_steps"]
        return self.sums["env_step"] / n if n else 0.0

    def projected_end(self, commands: int) -> float:
        """Episode time at which ``commands`` more commands would be done, at this episode's mean pace."""
        return (self.now() - self.t0) + int(commands) * self.step_mean()

    def allows(self, commands: int) -> bool:
        if self.budget_s <= 0.0 or not self.open or self.counts["env_steps"] == 0:
            return True
        return self.projected_end(commands) <= self.budget_s

    def stop(self, commands: int):
        elapsed = self.now() - self.t0
        self.stop_reason = (
            f"wall-clock budget: {elapsed:.1f} s elapsed after {self.counts['env_steps']} commands; the next "
            f"{int(commands)} commands at {self.step_mean():.3f} s per env.step would end after "
            f"{self.projected_end(commands):.1f} s > {self.budget_s:.0f} s")
        self.ended = True
        print(f"[robosyn_team] episode {self.episode}: FAILURE reported by the policy, {self.stop_reason}. "
              "The episode is ended as a failure instead of running into the evaluation time limit.",
              flush=True)

    # ------------------------------------------------------------------ report
    def summary(self) -> dict:
        end = self.last_return if self.last_return is not None else self.now()
        total = end - self.t0
        s = self.sums
        out = dict(
            episode=self.episode,
            time_to_first_action_s=None if self.first_action is None else round(self.first_action, 3),
            inference_s=round(s["inference"], 3),
            env_step_s=round(s["env_step"], 3),
            success_check_s=round(s["success_check"], 3),
            policy_other_s=round(s["policy"] - s["inference"] - s["env_step"] - s["success_check"], 3),
            outside_policy_s=round(s["outside"], 3),
            total_s=round(total, 3),
            env_step_mean_s=round(self.step_mean(), 4),
            env_step_max_s=round(self.step_max, 4),
            **self.counts,
            budget_s=self.budget_s or None,
            stopped_by_policy=self.stop_reason,
        )
        return out

    def finish(self):
        if not self.open:
            return
        self.open = False
        summary = self.summary()
        self.last_summary = summary
        print(f"[robosyn_team] timing: {json.dumps(summary)}", flush=True)
        if self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(summary) + "\n")
            except OSError:
                pass
