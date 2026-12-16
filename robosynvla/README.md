# RoboSynVLA workspace

This directory is the workspace in which the PeaceVLA models were built: data download and
conversion, collection of further synthetic episodes, dataset merging, π0.5 training, export,
closed-loop evaluation and packaging. The scripts resolve the workspace root from their own
location (`scripts/common.sh`). They expect this layout next to them:

```
upstream/      RoboSynChallenge at the commit in VERSION_LOCK.json, with patches/ applied
EmbodiChain/   EmbodiChain v0.2.4
data/          datasets (data/lerobot_dataset/...), split manifests, caches
runs/          checkpoints, normalization assets, evaluation records
exports/       bfloat16 inference exports
```

`make setup-core setup-pi05` builds the two Python environments (`scripts/setup_env.sh`), and
`make test` runs the unit tests in `tests/`.

## Steps and their scripts

| Step | Scripts |
|---|---|
| Download the released data and weights, check them | `download.sh`, `cache_hf_tree.py`, `validate_dataset.py`, `validate_artifact_lock.py` |
| Real data: project to the 14 joint representation, make the split | `prepare_real_data.sh`, `project_real_joint14.py`, `make_real_split.py` |
| Randomization profiles | `make_factorized_configs.py`, `make_rangeshift_profiles.py`, `make_camera_profiles.py`, `config/randomization/<task>/<profile>/` and `../tools/sim_data_v2/` |
| Collect expert episodes under a profile | `collect.sh`, `collect_matrix.sh`, `convert_dataset.sh` |
| Merge collected batches with the released data | `build_plus_dataset.sh`, `build_v2mix.sh`, `merge_v21_datasets.py`, `verify_merged_dataset.py` |
| Normalization statistics of the sim and real mix | `openpi_mixed_norm_stats.py`, `precompute_mixed_norm.sh`, `validate_norm_asset.py` |
| Train (stage 1) and continue (stages 2 and 3) | `train.sh`, `continue_training.sh`, `openpi_train.py`, `domain_mix.py`, `task_weights.py` |
| Export, self-check and average checkpoints | `export_pi05_checkpoint.py`, `export_when_ready.sh`, `golden_pi05.py`, `soup_pi05_params.py` |
| Closed-loop evaluation in simulation | `eval.sh`, `eval_sweep.sh`, `sweep_runner.sh`, `parse_eval_log.py`, `leaderboard.py`, `compare_models.py` |
| Offline error on withheld real demonstrations | `real_val_offline_ts.py`, `rv_paired.py`, `rv_table.py` |
| Package for submission | `make_pi05_manifest.py`, `package_submission.sh`, `validate_submission.py` |

## The final recipe

The settings of every run are in `launchers/`. The final model follows this path.

1. Stage 1, 30k steps on synthetic data, batch 512 (`train.sh pi05 all10 <gpus>`, synthetic
   domain). The preliminary model continues this run for 10k steps on the merged set of the first
   round (`continue_training.sh ... sim`).
2. Stage 2, 45k further steps with 10 % real samples, batch 256 (`continue_training.sh ... mixed`,
   where `ROBOSYN_MIX_REAL_RATIO` defaults to 0.1).
3. Stage 3, 20k further steps with 50 % real samples, time compression 2 and the full synthetic set.
   `../tools/release/launch_v2mix2_seed_87.sh` holds the exact environment of the four seeds:
   `ROBOSYN_SIM_DATASET_REPO=synth/all10_sim_v2mix2`, `ROBOSYN_MIX_REAL_RATIO=0.5`,
   `ROBOSYN_REAL_TIME_SCALE=2`, `ROBOSYN_BATCH=256`.
4. `soup_pi05_params.py` averages the four final checkpoints, and `export_pi05_checkpoint.py`
   writes the bfloat16 export that the evaluation package loads.

`launchers/train_node/` holds the training launchers, `launchers/sim_node/` the collection and
evaluation queues of the simulation node, `launchers/h100_pods/` the co-training launcher for the
H100 pods and `launchers/rtx5090_pods/` the evaluation and collection stack of the RTX 5090 pods.
