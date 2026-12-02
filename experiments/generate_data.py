"""创建固定的数据划分。已有划分只校验，不覆盖。"""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from experiments.common import read_json, write_json
from scheduler.generator import calibrated_capacity, generate_tasks, load_tasks, save_tasks
from scheduler.settings import LOADS, ROOT, load_config, load_nodes
from scheduler.task import TaskSpec

SPLITS = ("train", "validation", "test", "generalization")
PRIORITY_SPLIT = "validation_priority"


@dataclass(frozen=True, slots=True)
class SequenceRecord:
    sequence_id: str
    load: str
    seed: int
    sha256: str
    tasks: tuple[TaskSpec, ...]


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_split(directory: Path, limit: int | None = None) -> list[SequenceRecord]:
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少 {manifest_path}，请先运行 python -m experiments.generate_data")
    manifest = read_json(manifest_path)
    records, used = [], {}
    for entry in manifest["sequences"]:
        load = entry["load"]
        used[load] = used.get(load, 0) + 1
        if limit is not None and used[load] > limit:
            continue
        path = directory / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"{path} 与固定数据清单的校验值不同")
        records.append(SequenceRecord(entry["sequence_id"], load, entry["seed"], entry["sha256"],
                                      tuple(load_tasks(path))))
    if not records:
        raise ValueError(f"{directory} 没有选中的任务序列")
    return records


def generate_split(data_dir: Path, split: str, *, split_options: dict[str, int] | None = None) -> dict[str, Any]:
    config = load_config("experiment")
    nodes = load_nodes()
    options = config["splits"][split] if split_options is None else split_options
    workload = config["workload"]
    scenarios = config["generalization"] if split == "generalization" else {load: {"base": load} for load in LOADS}
    directory = data_dir / split
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "generator_version": 1, "split": split, "nodes": [asdict(n) for n in nodes],
        "workload": workload, "capacity": calibrated_capacity(nodes, workload),
        "split_options": options, "scenarios": scenarios,
    }
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if any(manifest.get(key) != value for key, value in metadata.items()):
            raise ValueError(f"固定划分 {directory} 配置已变化，请向新 --data-dir 生成数据")
        read_split(directory)
        return manifest
    entries = []
    sequences = iter(np.random.SeedSequence(options["seed"]).spawn(len(scenarios) * options["per_load"]))
    for label, scenario in scenarios.items():
        overrides = {key: value for key, value in scenario.items() if key != "base"}
        for index in range(options["per_load"]):
            sequence_id = f"{split}-{label}-{index:02d}"
            seed = int(next(sequences).generate_state(1, dtype=np.uint64)[0])
            tasks = generate_tasks(nodes, workload, scenario["base"], seed, **overrides)
            path = directory / f"{sequence_id}.csv"
            save_tasks(path, tasks)
            entries.append({"sequence_id": sequence_id, "load": label, "seed": seed,
                            "file": path.name, "sha256": digest(path)})
    manifest = {**metadata, "sequences": entries}
    write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--split", choices=(*SPLITS, PRIORITY_SPLIT), action="append")
    args = parser.parse_args()
    for name in args.split or SPLITS:
        manifest = generate_split(args.data_dir, name)
        print(f"{name}: {len(manifest['sequences'])} fixed sequences, estimated capacity={manifest['capacity']:.6f}")


if __name__ == "__main__":
    main()
