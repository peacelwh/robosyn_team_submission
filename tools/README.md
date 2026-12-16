# Tools

| Directory | Purpose |
|---|---|
| `apply_finals_runtime.py`, `real_lag_sim.py`, `real_speed_lag.py`, `replay_real_demos.py` | Offline checks of the guard layer on the real demonstrations (replay, actuator lag, execution speed) |
| `sim_data_v2/` | Second-round randomization profile `final_v2`: generator `make_v2_profiles.py`, per-task specifications under `profiles_v2/`, expert validation (`run_expert_task.sh`, `policy/expert_v2`), collection script and notes in `PROFILES.md` |
| `expert_retreat/` | Revised handle basket expert: `make_action_config_retreat.py` rewrites the action graph so that the left arm holds, lifts by 8 cm and then retreats. `REPORT_zh.md` documents the change and its evaluation |
| `corrective_demos/` | Item assembly study: diagnostics (`ia_diag.py`), closed-loop corrective expert (`collect_corrective.py`) and policy takeover collection (`collect_dagger.py`, `policy_server.py`) |
| `official_replay/` | Variants of the official evaluator that run a fixed list of seeds or replay logged actions open loop |
| `timeout_ab/` | Closed-loop comparison of the frozen package and the timeout correction |
| `real_robot_evidence/` | Download of the final-round evidence bundles by HTTP range requests and the analysis behind the appendix of the report |
| `release/` | Hub upload of one export with checksum verification, download verification, comparison of evaluation runs and the launcher of the final training seeds |

The seed lists of the official evaluation are not included. `sim_data_v2/seeds/` only holds our own
plain seed lists.
