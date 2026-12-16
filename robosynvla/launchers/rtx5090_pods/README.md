# /shared/robosyn/eval5090 — π0.5 closed-loop evaluation on the CCI RTX 5090 pods (rebuilt 2026-10-29)
bootstrap_5090.sh   idempotent pod setup: code/env from ../stage tars (relocated, incl. core-env finders), NVIDIA graphics
                    userspace (cached nvidia_userspace_<driver>.tar, else nv_prep.sh from tuna's Ubuntu driver debs),
                    nvoptix.bin -> /usr/share/nvidia, embodichain_data.tar, F7 export -> /shared/robosyn/exports, replay
                    profiles (hb_replay_kit_3090.tgz), git stubs, renderer smoke + golden check. Always work from /r.
run_replay_5090.sh  handle_basket replay: off_a (official prelim config) + off_h (public collection config), 100 eps each.
                    env: GPU_A GPU_H MAX_EP. Local run root /r/runs_5090, mirrored (no mp4) to runs/<host>/ every 60 s.
logs/               per-run logs/status/done files; renderer_smoke*.log, golden_f7.log, bootstrap*.log, pull.log
Gotchas: long /opt/... path makes DexSim assert in OptiXMaterialMgr::CreateMaterial -> use /r; pods lack GL/Vulkan
userspace; 162<->3090 unreachable, 162->87-1 OK; JAX mem fraction 0.25 (renderer takes ~24 GB).
