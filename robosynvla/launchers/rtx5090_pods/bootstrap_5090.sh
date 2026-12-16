#!/bin/bash
# bootstrap_5090.sh — prepare π0.5 closed-loop evaluation on a CCI RTX 5090 pod from /aoss artifacts. Idempotent.
#   project+envs from stage/{code,cache_src,env}.tar (relocated like run_pi05_real.sh), NVIDIA graphics userspace
#   (built once, cached as eval5090/nvidia_userspace_<driver>.tar), scene assets, F7 bf16 export, replay profiles.
set -u
A=/shared/robosyn; S=$A/stage; D=$A/eval5090; R=/opt/robosyn_local/wenhao/RoboSynVLA; OLD=/workspace/RoboSynVLA
log(){ echo "$(date '+%F %T') $*"; }
waitfor(){ local n=0; until [ -f "$1" ]; do sleep 15; n=$((n+1)); [ $n -gt 240 ] && { log "TIMEOUT waiting for $1"; exit 9; }; done; }
if [ ! -x $R/.conda/robosyn/bin/python ]; then
  log "untar code/env to $R"; rm -rf $R; mkdir -p $R; t0=$(date +%s)
  tar -C $R -xf $S/code.tar && tar -C $R -xf $S/cache_src.tar && tar -C $R -xf $S/env.tar || { log UNTAR_FAIL; exit 2; }
  V=$R/upstream/policy/pi05/.venv; SPK=$V/lib/python3.11/site-packages
  ln -sfn $R/.conda/robosyn/bin/python $V/bin/python
  sed -i "s#$OLD#$R#g" $V/pyvenv.cfg $SPK/_editable_impl_openpi.pth $SPK/_editable_impl_openpi_client.pth $SPK/lerobot.pth \
      $SPK/__editable___embodichain_0_2_4_finder.py $SPK/__editable___robosynchallenge_0_0_0_finder.py
  log "code/env ready in $(( $(date +%s)-t0 )) s"
fi
V=$R/upstream/policy/pi05/.venv
CSP=$R/.conda/robosyn/lib/python3.11/site-packages; left=$(grep -rl --include="*.pth" --include="*finder.py" --include="*.egg-link" -e "$OLD" $CSP $V/lib/python3.11/site-packages 2>/dev/null); [ -n "$left" ] && { echo "$left" | xargs sed -i "s#$OLD#$R#g"; log "relocated $(echo "$left" | wc -l) more path-bound files"; }
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); NU=$R/data/nvidia-userspace; NT=$D/nvidia_userspace_$DRV.tar
if [ ! -f $NU/env.sh ]; then
  mkdir -p $R/data
  if [ -f $NT ]; then log "untar cached NVIDIA userspace $NT"; tar -C $R/data -xf $NT
  else log "build NVIDIA userspace for driver $DRV"; t0=$(date +%s)
       ROBOSYN_NVIDIA_DISTRO=ubuntu2404 bash $R/scripts/setup_nvidia_userspace.sh > $D/nvidia_userspace_build.log 2>&1 || { log "NV_FAIL (see nvidia_userspace_build.log)"; tail -5 $D/nvidia_userspace_build.log; exit 3; }
       tar -C $R/data -cf $NT.part nvidia-userspace && mv $NT.part $NT; log "NVIDIA userspace built+cached in $(( $(date +%s)-t0 )) s"
  fi
fi
grep -q 'conda/robosyn/lib' $NU/env.sh || echo "export LD_LIBRARY_PATH=\"\$LD_LIBRARY_PATH:$R/.conda/robosyn/lib\"" >> $NU/env.sh   # libOpenGL etc. live in the conda env
if ! ( . $NU/env.sh; $R/.conda/robosyn/bin/python -c "import cv2, dexsim" ) > /dev/null 2>&1; then
  mkdir -p $R/gl_libs && tar -C $R/gl_libs -xf $S/gl_libs.tar && tar -C $R/gl_libs --skip-old-files -xf $D/x11_jammy_libs.tar \
    && echo "export LD_LIBRARY_PATH=\"\$LD_LIBRARY_PATH:$R/gl_libs\"" >> $NU/env.sh && log "cv2/dexsim needed the bundled GL + X11 libs"
  ( . $NU/env.sh; for so in $(find $R/.conda/robosyn/lib/python3.11/site-packages/dexsim $R/.conda/robosyn/lib/python3.11/site-packages/cv2 -name "*.so*" 2>/dev/null | head -60); do ldd $so 2>/dev/null; done | grep "not found" | sort -u | sed "s/^/  unresolved: /" ) | head -20
  ( . $NU/env.sh; $R/.conda/robosyn/bin/python -c "import cv2, dexsim" ) > /dev/null 2>&1 || { log "IMPORT_BROKEN even with bundled libs: $( . $NU/env.sh; $R/.conda/robosyn/bin/python -c 'import cv2, dexsim' 2>&1 | tail -1 | cut -c1-160)"; exit 6; }
fi
export ROBOSYN_ALLOW_BUSY_GPU=1   # fresh pods sometimes report a spurious 100 % utilization sample
# base cache from 87 (robot assets, md5-checked by EmbodiChain) + the task object assets it lacks, taken from the 3090
# (PaperCup, SimResources, SlidingBoxDrawer, TableWare; never overwrite CobotMagicArm/UniversalRobots, never copy assembled/)
if [ ! -d $R/data/cache/embodichain_data ]; then
  waitfor $D/embodichain_data.tar; log "untar embodichain_data (87 copy)"; tar -C $R/data/cache -xf $D/embodichain_data.tar || exit 4
  [ -f $D/assets_extra_3090.tar ] && { tar -C $R/data/cache -xf $D/assets_extra_3090.tar && log "added task object assets from the 3090 cache"; }
fi
Z=$R/data/cache/embodichain_data/download/SimResources; X=$R/data/cache/embodichain_data/extract/SimResources
[ -s $Z/embodisim_resources.zip ] || { mkdir -p $Z && cp -f $D/embodisim_resources.zip $Z/ && log "installed embodisim_resources.zip"; }
[ -d $X ] && [ -n "$(ls -A $X 2>/dev/null)" ] || { mkdir -p $X && python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $Z/embodisim_resources.zip $X && log "extracted SimResources ($(find $X -type f | wc -l) files)"; }
waitfor $D/f7_export.tar
[ -f $R/exports/.f7_ready ] || { log "untar F7 export"; mkdir -p $R/exports; tar -C $R/exports -xf $D/f7_export.tar && touch $R/exports/.f7_ready || exit 5; }
bash $D/fix_git_stubs.sh
tar -C $R -xzf $D/hb_replay_kit_3090.tgz && log "replay profiles off_a/off_h installed"
mkdir -p $R/data/tools/bin
[ -e $R/data/tools/bin/ffmpeg ] || ln -sfn "$($R/.conda/robosyn/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" $R/data/tools/bin/ffmpeg
ln -sfn $R /r; cd /r   # short path: DexSim asserts in OptiXMaterialMgr::CreateMaterial under the long /opt/... prefix
SHN=$R/data/nvidia-userspace/root/usr/share/nvidia; if [ -f $SHN/nvoptix.bin ] && [ ! -f /usr/share/nvidia/nvoptix.bin ]; then mkdir -p /usr/share/nvidia && cp -n $SHN/* /usr/share/nvidia/; log "installed OptiX denoiser data to /usr/share/nvidia"; fi
for a in 1 2 3; do log "renderer smoke (GPU 0) attempt $a"; bash scripts/renderer_smoke.sh click_bell clear 0 > $D/renderer_smoke_$(hostname | cut -c1-12).log 2>&1; src=$?; [ $src = 0 ] && break; sleep 15; done
log "renderer smoke rc=$src : $(tail -2 $D/renderer_smoke_$(hostname | cut -c1-12).log | tr '\n' ' ' | cut -c1-200)"
log "golden check F7 (GPU 0)"; ROBOSYN_JAX_GPU=0 $V/bin/python scripts/golden_pi05.py check exports/pi05_all10_sim_f7_40000_bf16 > $D/golden_f7.log 2>&1; log "golden rc=$? : $(tail -3 $D/golden_f7.log | tr '\n' ' ')"
log BOOTSTRAP_DONE
