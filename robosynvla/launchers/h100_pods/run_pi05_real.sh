#!/bin/bash
# ACP (4xH100) or CCI: pi0.5 sim+real co-training for the real-robot final, continued from a checkpoint on /aoss.
#   MODEL=all10_c2L_r50 SRC=all10_mix_c2L SRC_STEP=74999 REAL_RATIO=0.5 EXTRA=10000 bash /shared/robosyn/acp/run_pi05_real.sh
#   optional: GPUS=0,1,2,3 SEED=31000 WORKERS=40 SIM_REPO=synth/all10_sim_plus3_D TASK_WEIGHTS="item_assembly=2"
#             TIME_SCALE=2 (ROBOSYN_REAL_TIME_SCALE: read the 10 Hz real demos TIME_SCALE x faster, so the policy's
#             real-scene pace fits the step limits at 10 Hz; norm stats get their own asset id)
#   STAGE_ONLY=1 stops after the local project and the start checkpoint are in place (smoke test on a CCI node).
# Persistent layout (shared by ACP pods and the CCI nodes): /shared/robosyn/stage (tars pulled from 87-1),
# /shared/robosyn/runs (checkpoints), /shared/robosyn/exports, /shared/robosyn/cache/openpi.  The pod-local project
# /opt/robosyn_local/wenhao/RoboSynVLA is rebuilt from the tars at every start (the pods cannot create /workspace,
# so the 87 conda env + pi05 venv are relocated: python symlink, pyvenv.cfg and the editable .pth/finder files are
# rewritten); the training set is untarred to local disk (FUSE random reads are too slow).
set -u
MODEL=${MODEL:?}; SRC=${SRC:?}; SRC_STEP=${SRC_STEP:?}; REAL_RATIO=${REAL_RATIO:-0.5}; EXTRA=${EXTRA:-10000}
GPUS=${GPUS:-0,1,2,3}; SEED=${SEED:-31000}; WORKERS=${WORKERS:-40}; SIM_REPO=${SIM_REPO:-synth/all10_sim_plus3_D}
A=/shared/robosyn; S=$A/stage; R=/opt/robosyn_local/wenhao/RoboSynVLA; CFG=pi05_base_robosynchallenge_full
OLD=/workspace/RoboSynVLA                 # the path the env was built at on 87
L=$A/acp/logs; mkdir -p $L; LOGF=$L/${MODEL}_$(hostname)_$(date +%m%d%H%M).log; exec > >(tee -a $LOGF) 2>&1
# geesefs hides a file from other nodes while it is open, so publish a closed heartbeat every 10 min for remote monitoring
( while true; do { echo "$(date '+%F %T') $(hostname)"; grep -aE "^#####" $LOGF | tail -1; tail -c 3000 $LOGF | tr '\r' '\n' | grep -a Progress | tail -1 | cut -c1-160; } > $L/$MODEL.hb.tmp 2>/dev/null; mv -f $L/$MODEL.hb.tmp $L/$MODEL.hb 2>/dev/null; sleep 600; done ) &
HB_PID=$!; trap "kill $HB_PID 2>/dev/null" EXIT
step() { echo; echo "##### $(date '+%F %T') $*"; }
step "0. host"; hostname; nproc; nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader; df -h / /opt 2>/dev/null | tail -2
# the staging from 87 (pull_87.sh on a CCI node) may still be running: wait for it (up to WAIT_STAGE_H hours)
staged() { for t in code cache_src env real simD_meta_data; do [ -f $S/$t.tar ] || return 1; done; (( $(ls $S/simD_videos_chunk-*.tar 2>/dev/null | wc -l) >= 19 )); }
t0=$(date +%s); until staged; do (( $(date +%s) - t0 > ${WAIT_STAGE_H:-3} * 3600 )) && { echo "staging incomplete after ${WAIT_STAGE_H:-3} h: $(ls $S)"; exit 2; }; echo "$(date '+%F %T') waiting for staging ($(ls $S/simD_videos_chunk-*.tar 2>/dev/null | wc -l)/19 chunks)"; sleep 300; done
if [ ! -f $R/.staged_ok ]; then
    step "1. local project from tars"
    rm -rf $R; mkdir -p $R; t0=$(date +%s)
    tar -C $R -xf $S/code.tar && tar -C $R -xf $S/cache_src.tar && tar -C $R -xf $S/env.tar || { echo UNTAR_FAIL; exit 2; }
    echo "code+env untarred in $(( $(date +%s)-t0 )) s"
    step "1b. relocate the path-bound env $OLD -> $R"
    V=$R/upstream/policy/pi05/.venv; SP=$V/lib/python3.11/site-packages
    ln -sfn $R/.conda/robosyn/bin/python $V/bin/python
    sed -i "s#$OLD#$R#g" $V/pyvenv.cfg $SP/_editable_impl_openpi.pth $SP/_editable_impl_openpi_client.pth $SP/lerobot.pth \
        $SP/__editable___embodichain_0_2_4_finder.py $SP/__editable___robosynchallenge_0_0_0_finder.py
    left=$(grep -rl --include='*.pth' --include='*finder.py' -e "$OLD" $SP 2>/dev/null | wc -l); echo "remaining old-path refs in .pth/finders: $left"
    # torchcodec needs FFmpeg shared libs by soname; the pods have none, so expose PyAV's vendored FFmpeg 7 libs under
    # the expected sonames (their transitive deps resolve through av.libs on LD_LIBRARY_PATH)
    AV=$SP/av.libs; SH=$R/ffmpeg_shim; mkdir -p $SH
    for lib in avutil avcodec avformat avdevice avfilter swscale swresample; do f=$(ls $AV/lib${lib}-*.so.* 2>/dev/null | head -1); [ -n "$f" ] && ln -sfn $f $SH/lib${lib}.so.$(basename $f | sed -E 's/.*\.so\.([0-9]+).*/\1/'); done
    export LD_LIBRARY_PATH=$SH:$AV:$R/.conda/robosyn/lib
    # OpenCV's native module links libGL.so.1 (+ GLX/X11 chain); the ACP image lacks it and DataLoader workers crash on
    # re-import.  Use 87's libraries (bundled in gl_libs.tar) only when the system cannot provide them.
    GL=$R/gl_libs; mkdir -p $GL; [ -f $S/gl_libs.tar ] && tar -C $GL -xf $S/gl_libs.tar
    if ! "$R/upstream/policy/pi05/.venv/bin/python" -c "import cv2.mat_wrapper" > /dev/null 2>&1; then
        export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$GL
        "$R/upstream/policy/pi05/.venv/bin/python" -c "import cv2.mat_wrapper" || { echo "CV2_BROKEN (libGL)"; exit 2; }
        echo "cv2 needs the bundled GL libraries"; touch $R/.needs_gl_libs
    fi
    mkdir -p $R/data/lerobot_dataset/synth $R/data/cache/openpi
    tar -C $R/data/lerobot_dataset/synth -xf $S/real.tar
    free_gb=$(df -BG --output=avail $R | tail -1 | tr -dc 0-9)
    if (( free_gb >= 220 )); then                      # normal: sim set on the pod's local disk
        D=$R/data/lerobot_dataset/synth/$(basename $SIM_REPO); mkdir -p $D
        tar -C $D -xf $S/simD_meta_data.tar
        ls $S/simD_videos_chunk-*.tar | xargs -P 4 -I{} tar -C $D -xf {}
    else                                               # small local disk: untar once onto /aoss (shared) and read through FUSE
        echo "only ${free_gb} GB free locally: using the shared copy on /aoss"
        U=$A/data_untar/$(basename $SIM_REPO); mkdir -p $U
        if [ ! -f $U/.untar_done ]; then
            tar -C $U -xf $S/simD_meta_data.tar && ls $S/simD_videos_chunk-*.tar | xargs -P 2 -I{} tar -C $U -xf {} && touch $U/.untar_done
        fi
        [ -f $U/.untar_done ] || { echo "shared untar incomplete"; exit 2; }
        ln -sfn $U $R/data/lerobot_dataset/synth/$(basename $SIM_REPO)
    fi
    echo "datasets ready in $(( $(date +%s)-t0 )) s: $(du -shL $R/data/lerobot_dataset/synth 2>/dev/null | cut -f1)"
    ln -sfn $A/cache/openpi/openpi-assets $R/data/cache/openpi/openpi-assets   # pi05_base etc. (not needed to continue)
    rm -rf $R/exports; ln -sfn $A/exports $R/exports
    mkdir -p $A/runs/pi05/assets $A/runs/pi05/checkpoints; cp -rn $R/runs/pi05/assets/. $A/runs/pi05/assets/   # norm stats
    "$R/.conda/robosyn/bin/python" -c "import sys; print('core python', sys.version.split()[0])" || { echo CORE_ENV_BROKEN; exit 2; }
    "$R/upstream/policy/pi05/.venv/bin/python" -c "import jax, openpi, openpi_client, lerobot, torch, torchcodec; print('jax', jax.__version__, jax.devices(), 'torch', torch.__version__, 'lerobot', lerobot.__file__)" || { echo VENV_BROKEN; exit 2; }
    touch $R/.staged_ok
fi
step "2. start checkpoint"
B=$A/runs/pi05/checkpoints/$CFG; src=$B/$SRC/$SRC_STEP; dst=$B/$MODEL
[ -f $src/_CHECKPOINT_METADATA ] || { echo "no checkpoint $src"; exit 2; }
if [ ! -d $dst/$SRC_STEP ]; then   # geesefs has no hard links (continue_training.sh would cp -al); copy, never symlink
    mkdir -p $dst; t0=$(date +%s); cp -r $src $dst/$SRC_STEP.part && mv $dst/$SRC_STEP.part $dst/$SRC_STEP
    echo "copied start checkpoint in $(( $(date +%s)-t0 )) s"
fi
[ "${STAGE_ONLY:-0}" = 1 ] && { step "STAGE_ONLY done"; exit 0; }
step "3. train $MODEL = $SRC@$SRC_STEP +$EXTRA, real_ratio $REAL_RATIO, time_scale ${TIME_SCALE:-1}, GPUs $GPUS"
cd $R
first=$(( ((SRC_STEP + 2000 + 1999) / 2000) * 2000 )); end=$(( SRC_STEP + EXTRA + 1 ))
for s in $(seq $first 2000 $(( SRC_STEP + EXTRA - 1500 ))) $end; do
    ROBOSYN_RUN_ROOT=$A/runs nohup setsid bash scripts/export_when_ready.sh "$MODEL" $s > $L/export_${MODEL}_$s.log 2>&1 < /dev/null &
done
export ROBOSYN_RUN_ROOT=$A/runs ROBOSYN_SIM_DATASET_REPO=$SIM_REPO ROBOSYN_MIX_REAL_RATIO=$REAL_RATIO ROBOSYN_TRAIN_SEED=$SEED
export ROBOSYN_SAVE_INTERVAL=2000 ROBOSYN_KEEP_PERIOD=2000 ROBOSYN_NUM_WORKERS=$WORKERS ${TASK_WEIGHTS:+ROBOSYN_TASK_WEIGHTS=$TASK_WEIGHTS}
export ROBOSYN_REAL_TIME_SCALE=${TIME_SCALE:-1}
export LD_LIBRARY_PATH=$R/ffmpeg_shim:$R/upstream/policy/pi05/.venv/lib/python3.11/site-packages/av.libs:$R/.conda/robosyn/lib
[ -f $R/.needs_gl_libs ] && export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$R/gl_libs
"$R/upstream/policy/pi05/.venv/bin/python" -c "import cv2.mat_wrapper" || { echo "CV2_BROKEN before training"; exit 2; }
[ -n "${VIDEO_BACKEND:-}" ] && export ROBOSYN_VIDEO_BACKEND=$VIDEO_BACKEND   # optional fallback: VIDEO_BACKEND=pyav
bash scripts/continue_training.sh "$SRC" "$SRC_STEP" "$MODEL" "$EXTRA" "$GPUS" mixed; rc=$?
echo "TRAIN_RC=$rc"; sleep 600   # let the last export finish
step "DONE rc=$rc"; ls $A/exports | grep "$MODEL"
