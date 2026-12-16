from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_episodes  # noqa: E402
import parse_eval_log  # noqa: E402
import run_manifest  # noqa: E402
import cache_hf_tree  # noqa: E402
import project_real_joint14  # noqa: E402
import analyze_domain_gap  # noqa: E402
import make_real_split  # noqa: E402
import domain_mix  # noqa: E402
import train_matrix  # noqa: E402
import openpi_eval  # noqa: E402


SAMPLE_LOG = """
========================= Starting Evaluation =========================
  Policy: act  |  Task: click_bell
  Episodes: 2  |  Seed: 0
  Expert planning feasibility check: enabled (max candidate seeds per episode: 100)
  Max env steps: 361 (deploy_config.max_steps=1000, gym_config.max_episode_steps=361)
======================================================================
 Expert Feasibility Check Attempt 1/100 , seed 209652396: \x1b[92mFEASIBLE\x1b[0m; check succeeded; planned_steps=5
Task success!
  Episode 1: \x1b[92mSUCCESS\x1b[0m; action_steps=40/361; inference=0.125000s over 4 calls
  [  1/2] success rate: 1/1 = 100.0%
 Expert Feasibility Check Attempt 1/100 , seed 398764591: \x1b[93mSKIP\x1b[0m; check failed (expert_action_generation_failed, planned_steps=0)
 Expert Feasibility Check Attempt 2/100 , seed 924231285: \x1b[92mFEASIBLE\x1b[0m; check succeeded; planned_steps=5
Task timeout!
  Episode 2: \x1b[91mFAIL\x1b[0m; action_steps=361/361; inference=0.250000s over 100 calls
  [  2/2] success rate: 1/2 = 50.0%
==================================================
  Evaluation Results Summary: 1/2 (50.0%)
==================================================
"""

SAMPLE_METRICS = {
    "schema_version": 1,
    "config": {"episode_count": 2, "seed": 0, "timeout_action_steps": 361,
               "task": "click_bell", "policy": "act", "setting": "clear"},
    # call-pooled: (4*0.125 + 100*0.25) / 104
    "summary": {"success_count": 1, "average_inference_time_seconds": (4 * 0.125 + 100 * 0.25) / 104},
    "episodes": [
        {"episode_index": 0, "candidate_index": 0, "episode_attempt_index": 0, "seed": 209652396,
         "success": True, "action_steps": 40, "expert_plan_steps": 5},
        {"episode_index": 1, "candidate_index": 2, "episode_attempt_index": 1, "seed": 924231285,
         "success": False, "action_steps": 361, "expert_plan_steps": 5},
    ],
    "feasibility_filter": {"enabled": True, "skipped_seed_count": 1},
}

LEGACY_LOG = """
========================= Starting Evaluation =========================
  Policy: act  |  Task: click_bell
  Episodes: 2  |  Seed: 0
  Max env steps: 1000 (deploy_config.max_steps=1000, gym_config.max_episode_steps=300)
======================================================================
Task success!
  Episode 1 policy eval timing: avg=0.125000s over 4 inference calls, env_steps=40/1000
  [  1/2] \x1b[92mSUCCESS\x1b[0m  (success rate: 1/1 = 100.0%)
Task timeout!
  Episode 2 policy eval timing: avg=0.250000s over 100 inference calls, env_steps=1000/1000
  [  2/2] \x1b[91mFAIL\x1b[0m  (success rate: 1/2 = 50.0%)
==================================================
  Evaluation Results Summary: 1/2 (50.0%)
==================================================
"""


class OpenPIEvalCompatibilityTest(unittest.TestCase):
    def test_checkpoint_resolution_accepts_zero_based_final_step(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            zero_based = base / "config" / "model" / "29999"
            zero_based.mkdir(parents=True)
            self.assertEqual(
                openpi_eval.resolve_checkpoint(base, "config", "model", 30000),
                zero_based,
            )

    def test_exact_checkpoint_id_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            exact = base / "config" / "model" / "30000"
            (base / "config" / "model" / "29999").mkdir(parents=True)
            exact.mkdir()
            self.assertEqual(
                openpi_eval.resolve_checkpoint(base, "config", "model", 30000),
                exact,
            )

    def test_missing_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                openpi_eval.resolve_checkpoint(
                    Path(directory), "config", "model", 30000
                )


class ParseEvalLogTest(unittest.TestCase):
    COMMON = dict(
        run_id="test_run", task="click_bell", policy="act", model="checkpoint",
        source_log="eval.log", upstream_commit="7503c7cb000bdf869cdba302e329724b3a223c75",
        expected_episodes=2,
    )

    def parse(self, setting="clear", metrics=SAMPLE_METRICS, log=SAMPLE_LOG):
        return parse_eval_log.parse_run(
            log, setting=setting, metrics=metrics,
            source_sha256=hashlib.sha256(log.encode()).hexdigest(), **self.COMMON,
        )

    def test_metrics_run_is_structured(self):
        records, summary = self.parse()
        self.assertEqual([record["success"] for record in records], [True, False])
        self.assertEqual([record["episode_seed"] for record in records], [209652396, 924231285])
        self.assertEqual([record["expert_plan_steps"] for record in records], [5, 5])
        self.assertEqual(records[1]["failure_type"], "timeout")
        self.assertEqual(records[0]["inference_calls"], 4)
        self.assertAlmostEqual(records[0]["action_efficiency"], 1 - 40 / 361)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["log_format"], "metrics_v2")
        self.assertFalse(summary["official_score"])
        self.assertTrue(summary["official_profile"])
        self.assertEqual(summary["feasibility_filter"]["skipped_seed_count"], 1)

    def test_latency_is_call_pooled_like_the_official_score(self):
        records, summary = self.parse()
        self.assertEqual(summary["inference_calls"], 104)
        self.assertAlmostEqual(summary["average_inference_time_seconds"], (4 * 0.125 + 100 * 0.25) / 104)
        # the old unweighted mean-of-episode-means differs and is labelled as such
        self.assertAlmostEqual(summary["episode_mean_policy_eval_seconds"], (0.125 + 0.25) / 2)
        self.assertEqual(records[0]["run_episodes"], 2)

    def test_latency_disagreement_with_evaluator_fails_closed(self):
        bad = json.loads(json.dumps(SAMPLE_METRICS))
        bad["summary"]["average_inference_time_seconds"] = 0.5
        with self.assertRaisesRegex(ValueError, "call-pooled latency"):
            self.parse(metrics=bad)

    def test_setting_override_mismatch_fails_closed(self):
        bad = json.loads(json.dumps(SAMPLE_METRICS))
        bad["config"]["setting"] = "light_only_x1p5"
        with self.assertRaisesRegex(ValueError, "config.setting"):
            self.parse(metrics=bad)

    def test_metrics_log_requires_json(self):
        with self.assertRaisesRegex(ValueError, "evaluation_metrics.json"):
            self.parse(metrics=None)

    def test_metrics_disagreement_fails_closed(self):
        bad = json.loads(json.dumps(SAMPLE_METRICS))
        bad["episodes"][0]["action_steps"] = 41
        with self.assertRaisesRegex(ValueError, "action_steps differ"):
            self.parse(metrics=bad)
        bad = json.loads(json.dumps(SAMPLE_METRICS))
        bad["config"]["seed"] = 7
        with self.assertRaisesRegex(ValueError, "seed disagrees"):
            self.parse(metrics=bad)

    def test_incomplete_log_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.parse(log=SAMPLE_LOG.replace("Episode 2:", "Episode 3:"))

    def test_project_profile_is_local_reference(self):
        metrics = json.loads(json.dumps(SAMPLE_METRICS))
        metrics["config"]["setting"] = "light_only"
        records, summary = self.parse(setting="light_only", metrics=metrics)
        self.assertEqual(records[0]["evaluation_scope"], "local_public_reference")
        self.assertFalse(summary["official_profile"])

    def test_official_looking_setting_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.parse(setting="hidden_official")

    def test_legacy_log_still_parses(self):
        records, summary = parse_eval_log.parse_run(
            LEGACY_LOG, setting="clear", metrics=None,
            source_sha256=hashlib.sha256(LEGACY_LOG.encode()).hexdigest(), **self.COMMON,
        )
        self.assertEqual(summary["log_format"], "legacy_v1")
        self.assertEqual([record["episode_seed"] for record in records], [209652396, 398764591])
        self.assertEqual(records[1]["env_steps"], 1000)

    def test_cli_parse_then_analyze(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "eval.log"
            metrics = root / "evaluation_metrics.json"
            episodes = root / "episodes.jsonl"
            run_summary = root / "run_summary.json"
            csv_summary = root / "summary.csv"
            json_summary = root / "summary.json"
            log.write_text(SAMPLE_LOG)
            metrics.write_text(json.dumps(SAMPLE_METRICS))
            subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts" / "parse_eval_log.py"), str(log),
                    "--metrics-json", str(metrics),
                    "--output", str(episodes), "--summary", str(run_summary),
                    "--run-id", "cli_run", "--task", "click_bell", "--policy", "act",
                    "--setting", "clear", "--model", "checkpoint",
                    "--upstream-commit", "7503c7cb000bdf869cdba302e329724b3a223c75",
                    "--expected-episodes", "2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts" / "analyze_episodes.py"),
                    str(episodes), "--csv", str(csv_summary), "--json", str(json_summary),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(len(episodes.read_text().splitlines()), 2)
            self.assertEqual(json.loads(run_summary.read_text())["official_score"], False)
            rows = json.loads(json_summary.read_text())
            self.assertEqual(rows[0]["episodes"], 2)
            self.assertAlmostEqual(rows[0]["score_sr75_eff20"], 75 * 0.5 + 20 * ((1 - 40 / 361) + 0) / 2)
            self.assertAlmostEqual(rows[0]["average_inference_time_seconds"], (4 * 0.125 + 100 * 0.25) / 104)


class AnalyzeEpisodesTest(unittest.TestCase):
    def records(self):
        return ParseEvalLogTest().parse()[0]

    def test_wilson_and_metrics(self):
        row = analyze_episodes.aggregate(self.records())[0]
        self.assertAlmostEqual(row["success_rate"], 0.5)
        self.assertAlmostEqual(row["wilson95_low"], 0.0945312057)
        self.assertAlmostEqual(row["wilson95_high"], 0.9054687943)
        self.assertEqual(row["successful_steps_mean"], 40)
        self.assertEqual(row["failure_counts"], {"timeout": 1})
        self.assertAlmostEqual(row["episode_mean_latency_p95"], 0.24375)

    def test_jsonl_validation_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.jsonl"
            records = self.records()
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            self.assertEqual(len(analyze_episodes.read_records([path])), 2)
            path.write_text(json.dumps(records[0]) + "\n" + json.dumps(records[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                analyze_episodes.read_records([path])

    def test_truncated_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.jsonl"
            records = self.records()
            path.write_text(json.dumps(records[0]) + "\n")  # 1 of 2 announced episodes
            with self.assertRaisesRegex(ValueError, "truncated"):
                analyze_episodes.read_records([path])

    def test_replayed_scenes_are_not_double_counted(self):
        first = self.records()
        # a second run with the same run seed replays the same episode seeds
        second = [dict(record, run_id="repeat_run") for record in first]
        row = analyze_episodes.aggregate(first + second)[0]
        self.assertEqual(row["episodes"], 2)
        self.assertEqual(row["repeated_scenes_dropped"], 2)
        self.assertAlmostEqual(row["wilson95_low"], 0.0945312057)

    def test_official_scope_requires_evidence(self):
        record = self.records()[0]
        record["evaluation_scope"] = "official_submission"
        record["setting"] = "hidden_official"
        with self.assertRaisesRegex(ValueError, "official_evidence_id"):
            analyze_episodes.validate_record(record, "memory", 1)


class RunManifestTest(unittest.TestCase):
    def test_start_and_finish_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "config").mkdir()
            (project / "environment").mkdir()
            (project / "config/tasks.tsv").write_text(
                "click_bell\tentry\tRoboSynChallenge/cobotmagic_Sim_click_bell\treal\tact\n"
            )
            (project / "config/artifacts.lock.json").write_text(
                json.dumps({"datasets": {}, "models": {}})
            )
            (project / "environment/act.freeze.txt").write_text("example==1\n")
            (project / "environment/core.freeze.txt").write_text("core==1\n")
            manifest = project / "run_manifest.json"
            start_args = type("Args", (), {
                "project_root": project,
                "output": manifest,
                "working_directory": project,
                "run_id": "manifest_test",
                "kind": "train",
                "task": "click_bell",
                "policy": "act",
                "data_domain": "sim",
                "data_adapter": "none",
                "dataset_repo_id": "RoboSynChallenge/cobotmagic_Sim_click_bell",
                "matrix_plan": None,
                "matrix_job_index": None,
                "setting": None,
                "evaluation_scope": None,
                "model": "model",
                "gpu_ids": "0",
                "command": ["--", "python", "train.py", "--seed", "1"],
            })()
            run_manifest.start_manifest(start_args)
            running = json.loads(manifest.read_text())
            self.assertEqual(running["status"], "running")
            self.assertEqual(running["command"], ["python", "train.py", "--seed", "1"])
            artifact = project / "train.log"
            artifact.write_text("done\n")
            finish_args = type("Args", (), {
                "output": manifest, "exit_code": 0, "artifact": [artifact]
            })()
            run_manifest.finish_manifest(finish_args)
            finished = json.loads(manifest.read_text())
            self.assertEqual(finished["status"], "succeeded")
            self.assertEqual(finished["outputs"][0]["sha256"], hashlib.sha256(b"done\n").hexdigest())

    def test_matrix_plan_binding_rejects_wrong_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = train_matrix.build_plan(
                matrix_id="matrix", policy="pi05", task="click_bell", gpu_ids="0",
                ratios=train_matrix.parse_csv_decimals("0,0.2"), seeds=[1000],
                split_seed=1000, extra_args=[],
            )
            plan = root / "plan.json"
            train_matrix.atomic_write_plan(plan, payload)
            state = run_manifest.matrix_plan_state(
                plan, 1, run_id="matrix_real0p2_seed1000", policy="pi05",
                task="click_bell", data_domain="mixed",
                model="click_bell_real0p2_seed1000",
            )
            self.assertEqual(state["training_seed"], 1000)
            self.assertEqual(state["real_ratio"], 0.2)
            with self.assertRaisesRegex(ValueError, "does not match"):
                run_manifest.matrix_plan_state(
                    plan, 0, run_id="wrong", policy="pi05", task="click_bell",
                    data_domain="sim", model="click_bell_sim_seed1000",
                )


class RealSplitTest(unittest.TestCase):
    def make_dataset(self, root: Path, episodes: int = 10) -> Path:
        dataset = root / "dataset"
        (dataset / "meta").mkdir(parents=True)
        records = [
            {"episode_index": index, "tasks": ["task"], "length": 100 + index}
            for index in range(episodes)
        ]
        (dataset / "meta/episodes.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records)
        )
        (dataset / "meta/info.json").write_text(json.dumps({"fps": 10}))
        (dataset / "derived_manifest.json").write_text("evidence\n")
        return dataset

    def test_deterministic_complete_disjoint_split(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = self.make_dataset(Path(directory))
            kwargs = {
                "task": "click_bell",
                "repo_id": "org/real",
                "revision": "a" * 40,
                "seed": 1000,
                "counts": (6, 2, 2),
            }
            first = make_real_split.build_payload(dataset, **kwargs)
            second = make_real_split.build_payload(dataset, **kwargs)
            self.assertEqual(first, second)
            make_real_split.validate_payload(first, set(range(10)))
            self.assertEqual(first["splits"]["train"]["episodes"], 6)
            all_indices = [
                index
                for name in make_real_split.SPLIT_NAMES
                for index in first["splits"][name]["episode_indices"]
            ]
            self.assertEqual(sorted(all_indices), list(range(10)))

    def test_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = self.make_dataset(Path(directory))
            payload = make_real_split.build_payload(
                dataset, task="click_bell", repo_id="org/real",
                revision="b" * 40, seed=7, counts=(6, 2, 2),
            )
            payload["splits"]["validation"]["episode_indices"][0] = \
                payload["splits"]["train"]["episode_indices"][0]
            payload["splits"]["validation"]["episode_indices"].sort()
            with self.assertRaisesRegex(ValueError, "overlaps"):
                make_real_split.validate_payload(payload)


class DomainMixTest(unittest.TestCase):
    class Meta:
        def __init__(self, mean):
            import numpy as np
            feature = {"dtype": "float32", "shape": [1]}
            self.features = {
                "observation.qpos": dict(feature),
                "action": dict(feature),
            }
            self.stats = {
                key: {
                    "mean": np.array([mean]), "std": np.array([1.0]),
                    "min": np.array([mean - 2]), "max": np.array([mean + 2]),
                    "count": np.array([10]),
                }
                for key in self.features
            }

    class Dataset:
        def __init__(self, prefix, length, mean):
            self.prefix = prefix
            self.length = length
            self.meta = DomainMixTest.Meta(mean)

        def __len__(self):
            return self.length

        def __getitem__(self, index):
            return self.prefix, index

    def test_balanced_epoch_and_mixture_stats(self):
        import pickle
        dataset = domain_mix.DomainBalancedDataset(
            self.Dataset("sim", 80, 0.0), self.Dataset("real", 10, 10.0), 0.2
        )
        sources = [dataset[index][0] for index in range(len(dataset))]
        self.assertEqual(len(dataset), 100)
        self.assertEqual(sources.count("real"), 20)
        self.assertEqual(sources.count("sim"), 80)
        self.assertAlmostEqual(dataset.meta.stats["action"]["mean"][0], 2.0)
        self.assertAlmostEqual(dataset.meta.stats["action"]["std"][0], math.sqrt(17.0))
        restored = pickle.loads(pickle.dumps(dataset))
        self.assertEqual(restored[4][0], "real")

    def test_coarse_real_timestamps_preserve_physical_window(self):
        target = {"action": [0.0, 0.04, 0.08, 0.12], "observation.qpos": [-0.04, 0.0]}
        quantized = domain_mix.quantize_timestamps(target, 10.0)
        self.assertEqual(quantized["action"], [0.0, 0.0, 0.1, 0.1])
        self.assertEqual(quantized["observation.qpos"], [-0.1, 0.0])


class TrainMatrixTest(unittest.TestCase):
    def test_full_ablation_is_deterministic_and_separates_seeds(self):
        ratios = train_matrix.parse_csv_decimals("0,0.01,0.05,0.1,0.2")
        kwargs = {
            "matrix_id": "pi05_click_bell_mix_v1",
            "policy": "pi05",
            "task": "click_bell",
            "gpu_ids": "0,1",
            "ratios": ratios,
            "seeds": [1000, 2000, 3000],
            "split_seed": 1000,
            "extra_args": ["--num-train-steps", "10000"],
        }
        first = train_matrix.build_plan(**kwargs)
        second = train_matrix.build_plan(**kwargs)
        self.assertEqual(first, second)
        self.assertEqual(len(first["jobs"]), 15)
        self.assertEqual(len({job["run_id"] for job in first["jobs"]}), 15)
        self.assertEqual(len({job["model_name"] for job in first["jobs"]}), 15)
        self.assertEqual(first["jobs"][0]["data_domain"], "sim")
        self.assertNotIn("ROBOSYN_MIX_REAL_RATIO", first["jobs"][0]["environment"])
        self.assertEqual(first["jobs"][-1]["environment"]["ROBOSYN_MIX_REAL_RATIO"], "0.2")
        self.assertEqual(first["jobs"][-1]["real_split_seed"], 1000)
        self.assertEqual(first["jobs"][-1]["training_seed"], 3000)
        self.assertEqual(
            first["jobs"][-1]["command"][-2:], ["--num-train-steps", "10000"]
        )

    def test_invalid_or_managed_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate real ratio"):
            train_matrix.parse_csv_decimals("0.1,0.10")
        with self.assertRaisesRegex(ValueError, "matrix-managed"):
            train_matrix.build_plan(
                matrix_id="bad", policy="act", task="click_bell", gpu_ids="0",
                ratios=train_matrix.parse_csv_decimals("0"), seeds=[1], split_seed=1000,
                extra_args=["--seed=2"],
            )
        self.assertIn("ROBOSYN_TRAIN_CONFIG", train_matrix.SANITIZED_ENV)
        self.assertIn("JAX_PLATFORMS", train_matrix.SANITIZED_ENV)

    def test_plan_file_is_immutable(self):
        payload = train_matrix.build_plan(
            matrix_id="matrix", policy="dp", task="click_bell", gpu_ids="0",
            ratios=train_matrix.parse_csv_decimals("0"), seeds=[1], split_seed=1000,
            extra_args=[],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            self.assertEqual(train_matrix.atomic_write_plan(path, payload), "created")
            self.assertEqual(train_matrix.atomic_write_plan(path, payload), "reused")
            changed = dict(payload)
            changed["gpu_ids"] = "1"
            with self.assertRaises(FileExistsError):
                train_matrix.atomic_write_plan(path, changed)

    def test_resume_requires_matching_matrix_binding(self):
        payload = train_matrix.build_plan(
            matrix_id="matrix", policy="act", task="click_bell", gpu_ids="0",
            ratios=train_matrix.parse_csv_decimals("0"), seeds=[1], split_seed=1000,
            extra_args=[],
        )
        job = payload["jobs"][0]
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            manifest = (
                project / "runs/manifests/train/click_bell/act"
                / job["run_id"] / "run_manifest.json"
            )
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"run_id": job["run_id"], "status": "succeeded"}))
            state = train_matrix.manifest_status(
                project, "act", "click_bell", job, payload["plan_sha256"]
            )
            self.assertEqual(state["status"], "invalid")
            manifest.write_text(json.dumps({
                "run_id": job["run_id"], "status": "succeeded",
                "train_matrix": {
                    "plan_sha256": payload["plan_sha256"], "job_index": 0,
                },
            }))
            state = train_matrix.manifest_status(
                project, "act", "click_bell", job, payload["plan_sha256"]
            )
            self.assertEqual(state["status"], "succeeded")


class CacheHubTreeTest(unittest.TestCase):
    def test_build_tree_preserves_sizes_and_lfs_hashes(self):
        plain = type("Sibling", (), {
            "rfilename": "README.md", "size": 12, "blob_id": "blob", "lfs": None,
        })()
        lfs = type("Lfs", (), {"sha256": "a" * 64})()
        large = type("Sibling", (), {
            "rfilename": "data/a.parquet", "size": 42, "blob_id": "pointer", "lfs": lfs,
        })()
        modified = type("Modified", (), {"isoformat": lambda self: "2026-08-06T00:00:00+00:00"})()
        info = type("Info", (), {
            "id": "org/repo", "sha": "b" * 40, "last_modified": modified,
            "siblings": [large, plain],
        })()
        tree = cache_hf_tree.build_tree(info)
        self.assertEqual(list(tree["files"]), ["README.md", "data/a.parquet"])
        self.assertEqual(tree["files"]["data/a.parquet"]["lfs_sha256"], "a" * 64)
        self.assertEqual(tree["files"]["README.md"]["size"], 12)


class RealJointProjectionTest(unittest.TestCase):
    def test_info_stats_and_parquet_projection(self):
        names = [f"axis_{index}" for index in range(32)]
        info = {"features": {
            "observation.state": {"shape": [32], "names": [names]},
            "action": {"shape": [32], "names": [names]},
        }}
        projected_info = project_real_joint14.project_info(info)
        expected_names = [names[index] for index in project_real_joint14.JOINT_INDICES]
        self.assertEqual(projected_info["features"]["observation.state"]["shape"], [14])
        self.assertEqual(projected_info["features"]["action"]["names"], expected_names)
        stats = {"action": {"mean": list(range(32)), "count": [2]}}
        projected_stats = project_real_joint14.project_vector_stats(stats)
        self.assertEqual(projected_stats["action"]["mean"], [int(name[5:]) for name in expected_names])
        self.assertEqual(projected_stats["action"]["count"], [2])
        legacy_info = project_real_joint14.project_info({
            "features": {
                "observation.state": {"shape": [32], "names": [names]},
                "action": {"shape": [32], "names": [names]},
                **{
                    key: {"shape": [3, 480, 640], "dtype": "video"}
                    for key in project_real_joint14.CAMERA_ALIASES
                },
            }
        }, "legacy")
        self.assertNotIn("observation.images.cam_high", legacy_info["features"])
        self.assertIn("cam_high.color", legacy_info["features"])
        self.assertNotIn("observation.state", legacy_info["features"])
        self.assertIn("observation.qpos", legacy_info["features"])

        import pyarrow as pa
        import pyarrow.parquet as pq
        values = [list(range(32)), list(range(32, 64))]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.parquet"
            output = Path(directory) / "output.parquet"
            arrays = {
                key: pa.array(values, type=pa.list_(pa.float32(), 32))
                for key in project_real_joint14.PROJECTED_KEYS
            }
            arrays["index"] = pa.array([0, 1], type=pa.int64())
            pq.write_table(pa.table(arrays), source)
            self.assertEqual(project_real_joint14.project_table(source, output), 2)
            table = pq.read_table(output)
            self.assertEqual(table["observation.state"].type.list_size, 14)
            self.assertEqual(table["action"][0].as_py(), [float(x) for x in project_real_joint14.JOINT_INDICES])


class DomainGapTest(unittest.TestCase):
    def test_distribution_metrics_are_finite_and_directional(self):
        import numpy as np
        sim = np.tile(np.arange(14, dtype=np.float64), (20, 1))
        sim += np.linspace(-1, 1, 20)[:, None]
        real = sim + 2.0
        rows, summary = analyze_domain_gap.compare("state", sim, real)
        self.assertEqual(len(rows), 14)
        self.assertTrue(all(row["standardized_mean_difference"] > 0 for row in rows))
        self.assertGreater(summary["median_abs_standardized_mean_difference"], 1)
        self.assertTrue(all(math.isfinite(row["normalized_wasserstein"]) for row in rows))
        reverse_rows, _ = analyze_domain_gap.compare("state", real, sim)
        for forward, reverse in zip(rows, reverse_rows, strict=True):
            self.assertAlmostEqual(
                forward["normalized_wasserstein"], reverse["normalized_wasserstein"]
            )


if __name__ == "__main__":
    unittest.main()
