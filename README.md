# PeaceVLA

**Time-Aligned Sim-Real Co-Training and Guarded Execution for Dual-Arm Manipulation**

Wenhao Li<sup>1,2</sup>, Yurong Liu<sup>3</sup>, Kai Kang<sup>4</sup>, Yilong Yin<sup>1,†</sup>, Liqiang Nie<sup>5,†</sup>

<sup>1</sup>Shandong University, <sup>2</sup>Shenzhen Loop Area Institute, <sup>3</sup>National University of Singapore,
<sup>4</sup>The Chinese University of Hong Kong, Shenzhen, <sup>5</sup>Harbin Institute of Technology (Shenzhen)

<sup>†</sup>Corresponding authors. Contact: wenhao.li@mail.sdu.edu.cn

Code of team PeaceVLA for the [RoboSynChallenge](https://robosyn-bench.net) at NeurIPS 2026.

One π0.5 policy serves all ten dual-arm tasks. It is trained on the released synthetic and real
demonstrations and on 13,082 further synthetic episodes that we generated with the released scripted
experts. On the robot, a guard layer resamples, blends and limits every action chunk.

| Round | Result |
|---|---|
| Preliminary round, simulation (official) | 56.3 % success, score 48.8, rank 6 of 47 |
| Final round, physical robot (official) | 54 of 200 trials (27.0 %), rank 8 of 19, Third Prize |
| Final model, our own simulation runs of the preliminary protocol | 68.4 % success |

## Contents

```
policy/robosyn_team/   evaluation package as submitted to the organisers (π0.5 runtime, guards, timing)
tests/, tools/*.py     unit tests and offline checks of the guard layer
robosynvla/            workspace used for data generation, training, export and evaluation
  scripts/             pipeline entry points (collect, build datasets, train, export, evaluate, compare)
  config/              task list, artifact locks and all randomization profiles
  patches/             the one change to the upstream OpenPI training configuration
  launchers/           the launch scripts we ran on our machines (site specific, see below)
  reports/             offline validation results on withheld real demonstrations
tools/
  sim_data_v2/         second-round randomization profile (generator, per-task specs, expert validation)
  expert_retreat/      revised handle basket expert (hold, lift, then retreat)
  corrective_demos/    item assembly study with corrective and DAgger-style demonstrations
  official_replay/     evaluator variants for fixed seed lists and open-loop replay
  timeout_ab/          closed-loop A/B check of the real-robot timeout correction
  real_robot_evidence/ download and analysis of the final-round evidence bundles
  release/             checkpoint averaging, Hub upload and download verification helpers
docs/                  package description and guard documentation
```

## Released artefacts

| What | Where |
|---|---|
| Final model (average of four seeds, bfloat16, 5.0 GB) | [`Bluexxx/pi05_robosyn_all10`](https://huggingface.co/Bluexxx/pi05_robosyn_all10), revision `4a3d4288be3c81dfbc42369a574789509d5762d6` |
| Models of the result and ablation tables | [`Bluexxx/pi05_robosyn_all10_paper_models`](https://huggingface.co/Bluexxx/pi05_robosyn_all10_paper_models) |
| Synthetic demonstrations that we generated (LeRobot v2.1) | [`Bluexxx/robosyn_peacevla_sim_demos`](https://huggingface.co/datasets/Bluexxx/robosyn_peacevla_sim_demos) |

The released challenge data (1,000 synthetic episodes per task and 600 real episodes) are not
redistributed here. They are available from the organisers.

## Method in brief

1. **Data.** The released synthetic set (10,000 episodes) is extended with five sets from the same
   scripted experts: new seeds (1,080), all ranges scaled by 1.3 and pose ranges scaled by 1.5
   (7,062), a new randomization profile that draws lighting and materials once per episode and widens
   appearance (4,540), and a revised handle basket expert (400). Only successful episodes are kept.
2. **Time alignment.** Real demonstrations are recorded at 10 Hz and are several times slower than
   the scripted experts. They are interpolated onto the 25 Hz synthetic time base and read at a
   compressed rate (factor 2), so one chunk of 50 actions covers 4 s of human motion.
3. **Training.** All parameters of π0.5 are trained with the OpenPI JAX code in three stages under
   one cosine schedule: 30k steps on synthetic data, 45k steps with 10 % real samples, and 20k steps
   with 50 % real samples, time compression and the full synthetic set. The last stage is run with
   four seeds and the four parameter sets are averaged.
4. **Guarded execution.** On the robot the runtime resamples each chunk to the chosen speed, blends
   the seam between chunks, limits the joint step to 0.15 rad and replays the last commands
   backwards when the arms stall. A per-episode clock reports timing and ends an episode before the
   organisers' wall-clock limit.

## Evaluating the released model

The package in `policy/robosyn_team/` plugs into the official `RoboSynChallenge` repository.
[`docs/SUBMISSION_PACKAGE.md`](docs/SUBMISSION_PACKAGE.md) describes the environment, the checkpoint
download and the evaluation commands, and [`docs/finals_runtime_guards.md`](docs/finals_runtime_guards.md)
describes the guard layer.

```bash
git clone https://github.com/EDEM-AI/RoboSynChallenge.git && cd RoboSynChallenge
cp -r /path/to/this/repo/policy/robosyn_team policy/
bash policy/robosyn_team/setup_env.sh
bash policy/robosyn_team/download_checkpoints.sh
bash policy/robosyn_team/eval.sh click_bell random 0 --max_episodes 20 --seed 0
```

The frozen final submission is commit `e252c12`. Commit `3edf870` adds the per-episode timing report
and the wall-clock budget, the correction made during the final evaluation. `SHA256SUMS` lists the
package files.

Tests that need neither a GPU nor the simulator:

```bash
python -m unittest discover -s tests -v                        # guard layer
python policy/robosyn_team/tests/test_real_robot_timeout.py    # timing and budget
```

## Reproducing data generation and training

`robosynvla/` is the workspace. It expects the two upstream repositories next to its scripts, at the
versions in [`robosynvla/VERSION_LOCK.json`](robosynvla/VERSION_LOCK.json), and the patch in
`robosynvla/patches/` applied to the upstream `policy/pi05`. See
[`robosynvla/README.md`](robosynvla/README.md) for the layout and the order of the steps.

```bash
cd robosynvla
git clone https://github.com/EDEM-AI/RoboSynChallenge.git upstream
git -C upstream checkout 45d9b9c4c78c66ef340a055697f3ad833ce567f4
git clone --branch v0.2.4 https://github.com/DexForce/EmbodiChain.git EmbodiChain
git -C upstream apply ../patches/openpi_training_config.diff
make setup-core setup-pi05
```

## Site-specific scripts

`robosynvla/launchers/` and several shell scripts under `tools/` are the scripts that ran on our
machines. They are kept as a record of the exact settings of every run. Host names, addresses and
home directories were replaced by placeholders (`train-node`, `sim-node`, `/workspace`, `/scratch`,
`/shared`), so these scripts need their paths edited before they run elsewhere. The entry points in
`robosynvla/scripts/` locate the workspace from their own position. A few helper scripts there carry
a workspace path near the top of the file.

## Licence and acknowledgements

Released under the Apache License 2.0 (see `LICENSE` and `NOTICE`). The work builds on
[RoboSynChallenge](https://github.com/EDEM-AI/RoboSynChallenge),
[EmbodiChain](https://github.com/DexForce/EmbodiChain) and
[OpenPI](https://github.com/Physical-Intelligence/openpi), and we thank the organisers for the
benchmark, the data and the evaluation on the robot.
