#!/bin/bash
# 162 CCI: as soon as env.tar is staged, rebuild the local project (code + cache_src + env) at
# /opt/robosyn_local/wenhao/RoboSynVLA, relocate the path-bound env exactly as run_pi05_real.sh does, import-test it on
# the 5090 and open the real dataset with the LeRobot loader (video decode through torchcodec + the conda ffmpeg libs).
S=/shared/robosyn/stage; R=/opt/robosyn_local/wenhao/RoboSynVLA; OLD=/workspace/RoboSynVLA
until [ -f $S/env.tar ]; do sleep 60; done
echo "$(date '+%F %T') env.tar present ($(stat -c %s $S/env.tar) bytes)"
rm -rf $R; mkdir -p $R; t0=$(date +%s)
tar -C $R -xf $S/code.tar && tar -C $R -xf $S/cache_src.tar && tar -C $R -xf $S/env.tar || { echo UNTAR_FAIL; exit 2; }
echo "untar $(( $(date +%s)-t0 ))s; $(du -sh $R | cut -f1)"
V=$R/upstream/policy/pi05/.venv; SPK=$V/lib/python3.11/site-packages
ln -sfn $R/.conda/robosyn/bin/python $V/bin/python
sed -i "s#$OLD#$R#g" $V/pyvenv.cfg $SPK/_editable_impl_openpi.pth $SPK/_editable_impl_openpi_client.pth $SPK/lerobot.pth \
    $SPK/__editable___embodichain_0_2_4_finder.py $SPK/__editable___robosynchallenge_0_0_0_finder.py
echo "remaining old-path refs: $(grep -rl --include='*.pth' --include='*finder.py' -e "$OLD" $SPK | wc -l)"
export LD_LIBRARY_PATH=$R/.conda/robosyn/lib HF_HOME=$R/data/cache/huggingface
$R/.conda/robosyn/bin/python -c "import sys; print('core python', sys.version.split()[0])"; echo "CORE_RC=$?"
$V/bin/python -c "import jax, openpi, openpi_client, lerobot, torch, torchcodec; print('jax', jax.__version__, jax.devices(), '| torch', torch.__version__, '| lerobot', lerobot.__file__)"; echo "SMOKE_ENV_RC=$?"
mkdir -p $R/data/lerobot_dataset/synth && tar -C $R/data/lerobot_dataset/synth -xf $S/real.tar
cd $R && HF_LEROBOT_HOME=$R/data/lerobot_dataset $V/bin/python - <<'PY'
import time; t = time.time()
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("synth/all10_real_joint14legacy", root="data/lerobot_dataset/synth/all10_real_joint14legacy", episodes=[0, 1])
x = ds[5]
print("real loader ok:", len(ds), "frames;", {k: tuple(v.shape) for k, v in x.items() if hasattr(v, "shape") and ("color" in k or k == "action")}, round(time.time() - t, 1), "s")
PY
echo "SMOKE_LOADER_RC=$?"
echo "$(date '+%F %T') SMOKE_DONE"
