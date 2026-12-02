"""Extend matched PPO checkpoints at three simulated CPU capacities."""
import argparse
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from algorithms.ppo import PPOPolicy, parameter_counts
from experiments.common import make_env, read_json, write_json
from experiments.generate_data import digest, read_split
from experiments.train import ValidationCallback
from experiments.validation import Validation
from scheduler.generator import calibrated_capacity, feasible_demands
from scheduler.node import NodeSpec
from scheduler.settings import ROOT, load_config, load_nodes

SCALES = (1, 1.5, 2)
WIDTHS = (128, 256)
SEEDS = (42, 43, 44)
STEPS = 30_720
INTERVAL = 10_240
TEST_SPLIT = "cpu_capacity_test"
TEST_OPTIONS = {"seed": 18181, "per_load": 20}
FOCUS = ("mean_turnaround", "p95_wait")
HISTORY = ROOT / "results/ppo81_wide/frozen.json"
DATA = ROOT / "data"


def capacity_nodes(nodes: tuple[NodeSpec, ...], scale: float) -> tuple[NodeSpec, ...]:
    return tuple(replace(node, cpu=int(node.cpu * scale)) for node in nodes)


def plan() -> dict[str, Any]:
    config = load_config("experiment")
    base = load_nodes()
    history = read_json(HISTORY)
    if history["nodes"] != [asdict(node) for node in base] or history["experiment"] != config:
        raise ValueError("Current node or experiment defaults differ from the historical checkpoints")
    manifests = {name: digest(DATA / name / "manifest.json") for name in ("train", "validation")}
    source = {}
    common = history["training_config"]
    for width, key in zip(WIDTHS, ("previous", "wide"), strict=True):
        source[str(width)] = {}
        expected = {**common, "hidden_sizes": [width, width]}
        if sorted(row["seed"] for row in history[key]) != list(SEEDS):
            raise ValueError("Historical checkpoints must supply the same three seeds at either width")
        for row in history[key]:
            path = Path(row["path"])
            metadata_path = path.with_name("metadata.json")
            metadata = read_json(metadata_path)
            if (digest(path) != row["sha256"] or digest(metadata_path) != row["metadata_sha256"]
                    or metadata["training_config"] != expected or metadata["actual_steps"] != expected["steps"]
                    or metadata["seed"] != row["seed"] or metadata["action_mode"] != "joint"
                    or metadata["nodes"] != history["nodes"] or metadata["experiment"] != config
                    or not metadata["include_backlog"] or metadata["n_actions"] != 81 or "mask_policy" in metadata
                    or any(metadata["data"][name]["manifest_sha256"] != sha for name, sha in manifests.items())):
                raise ValueError(f"Historical training conditions differ: {path}")
            source[str(width)][str(row["seed"])] = {
                "path": path.relative_to(ROOT).as_posix(), "sha256": row["sha256"],
                "best_step": metadata["best_step"], "parameter_counts": metadata["parameter_counts"],
            }
    capacities = {}
    for scale in SCALES:
        nodes = capacity_nodes(base, scale)
        if feasible_demands(nodes, config["workload"]) != feasible_demands(base, config["workload"]):
            raise ValueError("Increasing CPU changed the task generator support")
        capacities[str(sum(node.cpu for node in nodes))] = {
            "scale": scale, "nodes": [asdict(node) for node in nodes],
            "estimated_capacity": calibrated_capacity(nodes, config["workload"]),
        }
    return {
        "capacities": capacities, "widths": list(WIDTHS), "seeds": list(SEEDS), "experiment": config,
        "source_models": source, "historical_plan_sha256": digest(HISTORY),
        "source_code_sha256": digest(Path(__file__)),
        "training_manifests": manifests, "original_training_config": common,
        "extra_steps": STEPS, "validation_steps": [0, *range(INTERVAL, STEPS + 1, INTERVAL)],
        "selection": ["unfinished_ratio", "cost_per_task", "earliest_step"],
        "training": "continue from selected historical checkpoint, including optimizer state",
        "inference": "deterministic PPO-81 with original resource mask and wait action",
        "test_split": TEST_SPLIT, "test_options": TEST_OPTIONS,
        "test_load_calibration_cpu": sum(node.cpu for node in base),
        "primary_load": "high", "primary_metrics": list(FOCUS),
        "bootstrap": {"seed": 20261, "resamples": 10_000, "stratified_by_load": True},
        "python": platform.python_version(),
        "versions": {package: version(package) for package in
                     ("torch", "stable-baselines3", "sb3-contrib", "gymnasium", "numpy", "pandas")},
    }


def train_cell(output: Path, protocol: dict[str, Any], cpu: str, width: int, seed: int) -> dict[str, Any]:
    name = f"cpu{cpu}-ppo{width}-seed{seed}"
    directory = output / "training" / name
    directory.mkdir(parents=True)
    with (directory / "worker.log").open("x", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            return continue_training(output, directory, protocol, cpu, width, seed)


def continue_training(
    output: Path, directory: Path, protocol: dict[str, Any], cpu: str, width: int, seed: int,
) -> dict[str, Any]:
    nodes = tuple(NodeSpec(**row) for row in protocol["capacities"][cpu]["nodes"])
    config = protocol["experiment"]
    training = read_split(DATA / "train")
    validation = read_split(DATA / "validation")
    source = protocol["source_models"][str(width)][str(seed)]
    source_path = ROOT / source["path"]
    if digest(source_path) != source["sha256"]:
        raise ValueError(f"Historical checkpoint changed: {source_path}")

    def sample(rng: np.random.Generator):
        return training[int(rng.integers(len(training)))].tasks

    torch.set_num_threads(1)
    env = Monitor(make_env(nodes, sample, config, record_events=False),
                  str(directory / "episodes"), info_keywords=("raw_return",))
    val_env = make_env(nodes, validation[0].tasks, config, record_events=False)
    validated = Validation(val_env, validation, directory)
    model_path = directory / "best_model.zip"
    start = perf_counter()
    try:
        model = MaskablePPO.load(source_path, env=env, device="cpu")
        model.set_logger(configure(str(directory), ["csv"]))
        if parameter_counts(model) != source["parameter_counts"] or model.seed != seed:
            raise ValueError("Loaded checkpoint architecture or seed differs")
        policy = PPOPolicy(model)
        policy.check_spaces(val_env)
        validated.evaluate(policy, 0, lambda: model.save(model_path))
        model.learn(protocol["extra_steps"], callback=ValidationCallback(validated, INTERVAL))
    finally:
        env.close()
        val_env.close()
    if model.num_timesteps != protocol["extra_steps"] or validated.last_step != protocol["extra_steps"]:
        raise RuntimeError("The continuation did not reach its declared schedule")
    result = {
        "cpu": int(cpu), "width": width, "seed": seed, "source": source, "actual_steps": model.num_timesteps,
        "best_step": validated.best_step, "best_validation_unfinished_ratio": validated.best_key[0],
        "best_validation_cost_per_task": validated.best_key[1], "elapsed_seconds": perf_counter() - start,
        "model": model_path.relative_to(output).as_posix(), "sha256": digest(model_path),
    }
    write_json(directory / "metadata.json", result)
    return result


def run(output: Path, workers: int) -> None:
    protocol = plan()
    output.mkdir(parents=True)
    write_json(output / "plan.json", protocol)
    jobs = [(cpu, width, seed) for cpu in protocol["capacities"] for width in WIDTHS for seed in SEEDS]
    results = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = {pool.submit(train_cell, output, protocol, *job): job for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"{len(results)}/{len(jobs)} CPU={result['cpu']} width={result['width']} "
                  f"seed={result['seed']} best_step={result['best_step']} "
                  f"seconds={result['elapsed_seconds']:.1f}", flush=True)
    results.sort(key=lambda result: (result["cpu"], result["width"], result["seed"]))
    write_json(output / "frozen.json", {"plan_sha256": digest(output / "plan.json"), "runs": results})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
