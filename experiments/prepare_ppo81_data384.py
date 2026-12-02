"""把原 PPO-81 训练集扩为每类负载 96 条，开发集使用原文件。"""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from typing import Any

import numpy as np

from experiments.common import read_json, write_json
from experiments.generate_data import digest, read_split
from scheduler.generator import calibrated_capacity, generate_tasks, save_tasks
from scheduler.settings import LOADS, ROOT, load_config, load_nodes

ADDITION_SEED = 13531
BASE_PER_LOAD = 24
TRAIN_PER_LOAD = 96


def prepare(source: Path, output: Path) -> None:
    config, nodes = load_config("experiment"), load_nodes()
    original = source / "train"
    development = source / "validation"
    original_manifest = original / "manifest.json"
    manifest = read_json(original_manifest)
    records, validation = read_split(original), read_split(development)
    if (Counter(r.load for r in records) != dict.fromkeys(LOADS, BASE_PER_LOAD)
            or Counter(r.load for r in validation) != dict.fromkeys(LOADS, config["splits"]["validation"]["per_load"])
            or manifest["workload"] != config["workload"]
            or manifest["nodes"] != [asdict(node) for node in nodes]
            or manifest["scenarios"] != {load: {"base": load} for load in LOADS}):
        raise ValueError("The original workload, training data or validation cases differ")
    all_seeds, all_hashes = set(), set()
    for existing in source.rglob("manifest.json"):
        previous = read_json(existing)
        if previous.get("split_options", {}).get("seed") == ADDITION_SEED:
            raise ValueError("The added training generator seed is already in use")
        for item in previous["sequences"]:
            all_seeds.add(item["seed"])
            all_hashes.add(item["sha256"])
    output.mkdir(parents=True, exist_ok=False)
    train_out, validation_out = output / "train", output / "validation"
    train_out.mkdir()
    validation_out.mkdir()
    for dirname, destination in ((original, train_out), (development, validation_out)):
        for item in read_json(dirname / "manifest.json")["sequences"]:
            copyfile(dirname / item["file"], destination / item["file"])
    copyfile(development / "manifest.json", validation_out / "manifest.json")

    extra_per_load = TRAIN_PER_LOAD - BASE_PER_LOAD
    seed_stream = iter(np.random.SeedSequence(ADDITION_SEED).spawn(len(LOADS) * extra_per_load))
    added: list[dict[str, Any]] = []
    for load in LOADS:
        for index in range(extra_per_load):
            seed = int(next(seed_stream).generate_state(1, dtype=np.uint64)[0])
            sequence_id = f"train-extra384-{load}-{index:02d}"
            path = train_out / f"{sequence_id}.csv"
            save_tasks(path, generate_tasks(nodes, config["workload"], load, seed))
            checksum = digest(path)
            if seed in all_seeds or checksum in all_hashes:
                raise ValueError(f"Added training sequence overlaps an existing split: {sequence_id}")
            all_seeds.add(seed)
            all_hashes.add(checksum)
            added.append({"sequence_id": sequence_id, "load": load, "seed": seed,
                          "file": path.name, "sha256": checksum})
    write_json(train_out / "manifest.json", {
        **manifest,
        "capacity": calibrated_capacity(nodes, config["workload"]),
        "split_options": {"per_load": TRAIN_PER_LOAD},
        "original_train_sha256": digest(original_manifest),
        "original_validation_sha256": digest(development / "manifest.json"),
        "added_training": {"seed": ADDITION_SEED, "per_load": extra_per_load},
        "sequences": [*manifest["sequences"], *added],
    })
    expanded = read_split(train_out)
    if (Counter(r.load for r in expanded) != dict.fromkeys(LOADS, TRAIN_PER_LOAD)
            or expanded[:len(records)] != records
            or read_split(validation_out) != validation
            or digest(validation_out / "manifest.json") != digest(development / "manifest.json")):
        raise RuntimeError("The expanded training pool failed its integrity check")
    print(f"Prepared {len(expanded)} training sequences with the original {len(validation)} development sequences.",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
