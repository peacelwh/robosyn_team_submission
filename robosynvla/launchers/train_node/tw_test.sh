cd /workspace/RoboSynVLA
export HF_LEROBOT_HOME=/workspace/RoboSynVLA/data/lerobot_dataset JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
ROBOSYN_TASK_WEIGHTS="sample_loading=3,item_assembly=2" nice -n 10 upstream/policy/pi05/.venv/bin/python - <<'PY'
import sys, time, collections
sys.path.insert(0, "scripts"); sys.path.insert(0, "upstream/policy/pi05/src")
from pathlib import Path
import lerobot.common.datasets.lerobot_dataset as ld
t = time.time()
meta = ld.LeRobotDatasetMetadata("synth/all10_sim")
ds = ld.LeRobotDataset("synth/all10_sim", delta_timestamps={"action": [i / meta.fps for i in range(50)]})
print("loaded", len(ds), "root", ds.root, f"{time.time()-t:.0f}s")
from task_weights import maybe_wrap
w = maybe_wrap(ds, Path(ds.root))
tasks = collections.Counter(int(ds.hf_dataset[int(i)]["task_index"]) for i in w.index_map[::2000])
print("sampled task_index histogram", sorted(tasks.items()))
item = w[123456]; print("item keys", sorted(item.keys())[:8], "task_index", int(item["task_index"]))
print("TW_TEST_OK")
PY
