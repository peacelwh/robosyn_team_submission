#!/usr/bin/env python3
"""Project official 32-D real robot state/action into sim-aligned 14-D joints.

The official real data stores 16 values per arm (7 joint/gripper values plus
position and 6-D rotation), while the simulator and its ACT/DP checkpoints use
7 joint/gripper values per arm.  This creates a provenance-tracked LeRobot copy
with indices [0:7, 16:23], reusing videos through hard links.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SCHEMA_VERSION = "robosyn.real_joint14.v1"
JOINT_INDICES = tuple(range(7)) + tuple(range(16, 23))
PROJECTED_KEYS = ("observation.state", "action")
CAMERA_ALIASES = {
    "observation.images.cam_high": "cam_high.color",
    "observation.images.cam_left_wrist": "cam_left_wrist.color",
    "observation.images.cam_right_wrist": "cam_right_wrist.color",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_vector_stats(stats: dict, camera_schema: str = "canonical") -> dict:
    projected = json.loads(json.dumps(stats))
    for key in PROJECTED_KEYS:
        for metric, values in projected.get(key, {}).items():
            if isinstance(values, list) and len(values) == 32:
                projected[key][metric] = [values[index] for index in JOINT_INDICES]
    if camera_schema == "legacy":
        if "observation.state" in projected:
            projected["observation.qpos"] = projected.pop("observation.state")
        for canonical, legacy in CAMERA_ALIASES.items():
            if canonical in projected:
                projected[legacy] = projected.pop(canonical)
    return projected


def project_info(info: dict, camera_schema: str = "canonical") -> dict:
    projected = json.loads(json.dumps(info))
    for key in PROJECTED_KEYS:
        feature = projected.get("features", {}).get(key)
        if not isinstance(feature, dict) or feature.get("shape") != [32]:
            raise ValueError(f"source feature {key!r} is not shape [32]")
        feature["shape"] = [14]
        names = feature.get("names")
        if isinstance(names, list) and len(names) == 1 and isinstance(names[0], list):
            names = names[0]
        if not isinstance(names, list) or len(names) != 32:
            raise ValueError(f"source feature {key!r} does not contain 32 names")
        feature["names"] = [names[index] for index in JOINT_INDICES]
    if camera_schema == "legacy":
        features = projected.get("features", {})
        features["observation.qpos"] = features.pop("observation.state")
        for canonical, legacy in CAMERA_ALIASES.items():
            if canonical not in features:
                raise ValueError(f"source camera feature is missing: {canonical}")
            features[legacy] = features.pop(canonical)
    return projected


def project_table(source: Path, destination: Path, camera_schema: str = "canonical") -> int:
    table = pq.read_table(source)
    for key in PROJECTED_KEYS:
        if key not in table.column_names:
            raise ValueError(f"{source}: missing {key}")
        values = np.asarray(table[key].to_pylist(), dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 32:
            raise ValueError(f"{source}: {key} has shape {values.shape}, expected (*, 32)")
        selected = np.ascontiguousarray(values[:, JOINT_INDICES])
        if not np.isfinite(selected).all():
            raise ValueError(f"{source}: {key} contains non-finite values")
        array = pa.FixedSizeListArray.from_arrays(pa.array(selected.reshape(-1)), 14)
        column_index = table.column_names.index(key)
        table = table.set_column(column_index, key, array)
    if camera_schema == "legacy":
        state_index = table.column_names.index("observation.state")
        table = table.set_column(state_index, "observation.qpos", table[state_index])
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, destination, compression="zstd")
    return table.num_rows


def hardlink_videos(source: Path, destination: Path, camera_schema: str) -> int:
    count = 0
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if camera_schema == "legacy":
            parts = list(relative.parts)
            parts[-2] = CAMERA_ALIASES[parts[-2]]
            relative = Path(*parts)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, target)
        count += 1
    return count


def build_projection(
    source: Path, temporary: Path, source_revision: str, camera_schema: str
) -> dict:
    info_path = source / "meta/info.json"
    if not info_path.is_file():
        raise ValueError(f"source metadata is missing: {info_path}")
    source_info = json.loads(info_path.read_text())
    projected_info = project_info(source_info, camera_schema)

    for name in ("README.md", ".gitattributes", "episode_mapping.json"):
        path = source / name
        if path.is_file():
            shutil.copy2(path, temporary / name)
    (temporary / "meta").mkdir(parents=True, exist_ok=True)
    for path in sorted((source / "meta").glob("*")):
        if path.name in {"info.json", "stats.json", "episodes_stats.jsonl"}:
            continue
        if path.is_file():
            shutil.copy2(path, temporary / "meta" / path.name)
    (temporary / "meta/info.json").write_text(
        json.dumps(projected_info, indent=2, sort_keys=True) + "\n"
    )
    source_stats = json.loads((source / "meta/stats.json").read_text())
    (temporary / "meta/stats.json").write_text(
        json.dumps(project_vector_stats(source_stats, camera_schema), indent=2, sort_keys=True) + "\n"
    )
    with (source / "meta/episodes_stats.jsonl").open() as input_handle, \
            (temporary / "meta/episodes_stats.jsonl").open("w") as output_handle:
        for line in input_handle:
            record = json.loads(line)
            record["stats"] = project_vector_stats(record["stats"], camera_schema)
            output_handle.write(json.dumps(record, sort_keys=True) + "\n")

    parquet_files = sorted((source / "data").rglob("*.parquet"))
    total_rows = sum(
        project_table(path, temporary / path.relative_to(source), camera_schema)
        for path in parquet_files
    )
    video_count = hardlink_videos(source / "videos", temporary / "videos", camera_schema)
    if len(parquet_files) != source_info.get("total_episodes"):
        raise ValueError("source parquet count does not match total_episodes")
    if total_rows != source_info.get("total_frames"):
        raise ValueError("projected parquet rows do not match total_frames")

    files = {}
    for path in sorted(temporary.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(temporary))] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_dataset": str(source),
        "source_revision": source_revision,
        "camera_schema": camera_schema,
        "joint_indices": list(JOINT_INDICES),
        "episodes": len(parquet_files),
        "rows": total_rows,
        "videos": video_count,
        "files": files,
    }
    (temporary / "derived_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def verify_projection(
    output: Path,
    expected_revision: str | None = None,
    expected_camera_schema: str | None = None,
) -> dict:
    manifest_path = output / "derived_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"derived manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported projection schema")
    if expected_revision and manifest.get("source_revision") != expected_revision:
        raise ValueError("derived dataset source revision does not match expected revision")
    manifest_camera_schema = manifest.get("camera_schema", "canonical")
    if expected_camera_schema and manifest_camera_schema != expected_camera_schema:
        raise ValueError("derived dataset camera schema does not match expected schema")
    problems = []
    for relative, metadata in manifest["files"].items():
        path = output / relative
        if not path.is_file():
            problems.append(f"missing {relative}")
        elif path.stat().st_size != metadata["bytes"]:
            problems.append(f"wrong size {relative}")
        elif sha256_file(path) != metadata["sha256"]:
            problems.append(f"wrong hash {relative}")
    for path in sorted((output / "data").rglob("*.parquet")):
        schema = pq.read_schema(path)
        expected_keys = (
            ("observation.qpos", "action")
            if manifest_camera_schema == "legacy"
            else PROJECTED_KEYS
        )
        for key in expected_keys:
            if schema.field(key).type.list_size != 14:
                problems.append(f"wrong {key} dimension in {path}")
    info = json.loads((output / "meta/info.json").read_text())
    expected_state_key = "observation.qpos" if manifest_camera_schema == "legacy" else "observation.state"
    if info.get("features", {}).get(expected_state_key, {}).get("shape") != [14]:
        problems.append(f"metadata is missing 14-D {expected_state_key}")
    if problems:
        raise ValueError("; ".join(problems[:20]))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--camera-schema", choices=("canonical", "legacy"), default="canonical")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        manifest = verify_projection(output, args.source_revision, args.camera_schema)
        print(
            f"verified existing projection: episodes={manifest['episodes']} "
            f"rows={manifest['rows']} videos={manifest['videos']} path={output}"
        )
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        manifest = build_projection(source, temporary, args.source_revision, args.camera_schema)
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    verify_projection(output, args.source_revision, args.camera_schema)
    print(
        f"created verified projection: episodes={manifest['episodes']} "
        f"rows={manifest['rows']} videos={manifest['videos']} path={output}"
    )


if __name__ == "__main__":
    main()
