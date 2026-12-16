import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from task_weights import TaskWeightedDataset, parse_weights, task_frame_ranges, weighted_index_map  # noqa: E402


def _provenance(tmp_path, spec):
    rows = [
        json.dumps({"episode_index": i, "source": f"/d/cobotmagic_Sim_{task}", "source_episode_index": 0, "frames": n})
        for i, (task, n) in enumerate(spec)
    ]
    path = tmp_path / "robosyn_merge_provenance.jsonl"
    path.write_text("\n".join(rows) + "\n")
    return path


def test_unit_weights_are_a_permutation(tmp_path):
    ranges = task_frame_ranges(_provenance(tmp_path, [("a", 10), ("b", 30), ("a", 5), ("c", 55)]))
    index_map, report = weighted_index_map(ranges, {}, 100, seed=3)
    assert sorted(index_map.tolist()) == list(range(100))
    assert report["a"]["frames"] == 15


def test_weights_scale_shares_and_keep_epoch_length(tmp_path):
    ranges = task_frame_ranges(_provenance(tmp_path, [("a", 20), ("b", 30), ("c", 50)]))
    index_map, report = weighted_index_map(ranges, parse_weights("a=4"), 100, seed=0)
    assert len(index_map) == 100
    assert report["a"]["share"] == pytest.approx(0.5, abs=0.01)
    in_a = sum(1 for i in index_map if i < 20)
    assert in_a == 50  # oversampled task repeats frames
    ds = TaskWeightedDataset(list(range(100)), tmp_path / "robosyn_merge_provenance.jsonl", {"c": 0.5})
    assert len(ds) == 100


def test_rejects_unknown_tasks_and_bad_weights(tmp_path):
    ranges = task_frame_ranges(_provenance(tmp_path, [("a", 10)]))
    with pytest.raises(ValueError):
        weighted_index_map(ranges, {"zzz": 2.0}, 10, seed=0)
    with pytest.raises(ValueError):
        parse_weights("a=0")
    with pytest.raises(ValueError):
        weighted_index_map(ranges, {}, 11, seed=0)  # provenance/dataset length mismatch
