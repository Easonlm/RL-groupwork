"""运行对齐决策预算的 MaskablePPO 与 Masked DQN 对照。"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from itertools import combinations
from math import isfinite
from pathlib import Path
from traceback import print_exc
from typing import Any

import pandas as pd
import torch

from algorithms.dqn import DQNPolicy
from experiments.common import read_json, write_json
from experiments.evaluate import Variant, model_variant, rule_variants, run_batch
from experiments.generate_data import PRIORITY_SPLIT, SPLITS, digest, generate_split, read_split
from experiments.metrics import DQN_METRICS, DQN_QUALITY, QUALITY, summarize
from experiments.train import selected_seeds, train_one
from experiments.train_dqn import train_dqn
from scheduler.settings import ROOT, load_config, load_nodes

CANDIDATES = {
    "ppo81": ("ppo", "joint", "PPO-81"),
    "dqn81": ("dqn", "joint", "DQN-81"),
    "double81": ("double_dqn", "joint", "Double-DQN-81"),
    "dueling81": ("dueling_double_dqn", "joint", "Dueling-Double-DQN-81"),
    "ppo21": ("ppo", "task", "PPO-21"),
    "dueling21": ("dueling_double_dqn", "task", "Dueling-Double-DQN-21"),
}
HELDOUT = "dqn_test"
PAIR_METRICS = ("mean_turnaround", "p95_wait", "long_mean_wait", *DQN_METRICS,
                "cpu_utilization", "memory_utilization", "decision_us")


def train_candidate(
    candidate: str, seed: int, mode: str, data_dir: Path, output: Path, learning_rate: float | None,
) -> dict[str, Any]:
    config = load_config("dqn")["comparison_modes"][mode]
    overrides = {key: config[key] for key in ("steps", "eval_every", "validation_per_load")}
    variant, action_mode, label = CANDIDATES[candidate]
    models, logs = output / "models", output / "logs"
    print(f"{mode} {label} seed={seed}", flush=True)
    row: dict[str, Any] = {"candidate": candidate, "seed": seed}
    try:
        if variant == "ppo":
            path = train_one(mode, seed, data_dir, models, logs, action_mode=action_mode, overrides=overrides)
        else:
            path = train_dqn(variant, action_mode, mode, seed, data_dir, models, logs, learning_rate=learning_rate)
        row["model"] = path.relative_to(output).as_posix()
    except RuntimeError as error:
        row["error"] = str(error)
        print_exc()
    return row


def train_candidate_logged(
    candidate: str, seed: int, mode: str, data_dir: Path, output: Path, learning_rate: float | None,
) -> dict[str, Any]:
    path = output / "workers" / f"{candidate}-seed{seed}.log"
    with path.open("x", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            return train_candidate(candidate, seed, mode, data_dir, output, learning_rate)
        except Exception as error:
            print_exc()
            return {"candidate": candidate, "seed": seed, "error": repr(error)}


def train(args: argparse.Namespace) -> None:
    if args.dqn_learning_rate is not None and (not isfinite(args.dqn_learning_rate) or args.dqn_learning_rate <= 0):
        raise ValueError("DQN learning rate must be finite and positive")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True)
    jobs = [(candidate, seed) for candidate in dict.fromkeys(args.candidate or CANDIDATES)
            for seed in dict.fromkeys(selected_seeds(args.mode, args.seed))]
    workers = min(args.workers, len(jobs))
    runs = []

    def record(row: dict[str, Any]) -> None:
        runs.append(row)
        runs.sort(key=lambda result: jobs.index((result["candidate"], result["seed"])))
        update = output / "runs.json.tmp"
        write_json(update, {"mode": args.mode, "workers": workers,
                            "planned_runs": [{"candidate": candidate, "seed": seed} for candidate, seed in jobs],
                            "runs": runs})
        update.replace(output / "runs.json")
        status = row.get("error", row.get("model"))
        print(f"{len(runs)}/{len(jobs)} {row['candidate']}/seed{row['seed']}: {status}", flush=True)

    if workers == 1:
        for candidate, seed in jobs:
            record(train_candidate(candidate, seed, args.mode, args.data_dir, output, args.dqn_learning_rate))
    else:
        (output / "workers").mkdir()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(train_candidate_logged, candidate, seed, args.mode, args.data_dir,
                                   output, args.dqn_learning_rate): (candidate, seed) for candidate, seed in jobs}
            for future in as_completed(pending):
                candidate, seed = pending[future]
                try:
                    row = future.result()
                except Exception as error:
                    row = {"candidate": candidate, "seed": seed, "error": repr(error)}
                record(row)
    if any("error" in row for row in runs):
        raise SystemExit(1)


def checkpoint_entries(run_dir: Path, data_dir: Path, candidates: list[str] | None = None) -> list[dict[str, Any]]:
    run_dir = run_dir.resolve()
    data = read_json(run_dir / "runs.json")
    experiment = load_config("experiment")
    nodes = [asdict(node) for node in load_nodes()]
    steps = load_config("dqn")["comparison_modes"][data["mode"]]["steps"]
    manifests = {split: digest(data_dir / split / "manifest.json") for split in ("train", "validation")}
    entries = []
    for row in data["runs"]:
        candidate, seed = row["candidate"], row["seed"]
        if candidates is not None and candidate not in candidates:
            continue
        if "error" in row:
            print(f"Recorded training failure {candidate}/seed{seed}: {row['error']}")
            continue
        path = run_dir / row["model"]
        metadata_path = path.with_name("metadata.json")
        metadata = read_json(metadata_path)
        algorithm, action_mode, _ = CANDIDATES[candidate]
        if (metadata["mode"] != data["mode"] or metadata["seed"] != seed
                or metadata["actual_steps"] != steps or not metadata["best_step"]
                or metadata["experiment"] != experiment or metadata["nodes"] != nodes
                or metadata["action_mode"] != action_mode
                or not metadata["include_backlog"]
                or (algorithm != "ppo" and metadata["algorithm"] != algorithm)
                or any(metadata["data"][split]["manifest_sha256"] != checksum
                       for split, checksum in manifests.items())):
            raise ValueError(f"{path} does not match the comparison protocol")
        checksum = digest(path)
        if checksum != metadata["model_sha256"][path.name]:
            raise ValueError(f"Checkpoint changed: {path}")
        entries.append({
            "candidate": candidate, "seed": seed, "path": str(path),
            "sha256": checksum, "metadata_sha256": digest(metadata_path),
        })
    if not entries:
        raise ValueError("No matching completed training run")
    return entries


def load_variants(entries: list[dict[str, Any]]) -> list[Variant]:
    variants = rule_variants(load_config("experiment")["aging_alpha"])
    torch.set_num_threads(1)
    for entry in entries:
        kind, action_mode, label = CANDIDATES[entry["candidate"]]
        path = Path(entry["path"])
        metadata_path = path.with_name("metadata.json")
        if digest(path) != entry["sha256"] or digest(metadata_path) != entry["metadata_sha256"]:
            raise ValueError(f"Frozen checkpoint or metadata changed: {path}")
        metadata = read_json(metadata_path)
        seed = entry["seed"]
        if kind == "ppo":
            policy = model_variant(path).policy
        else:
            policy = DQNPolicy.load(path)
            if policy.network.variant != kind:
                raise ValueError(f"Wrong Q-network variant: {path}")
        variants.append(Variant(
            label, f"{label}-seed{seed}", policy, entry["sha256"], seed,
            metadata["training_seconds_including_validation"], metadata["include_backlog"],
            {"model_path": str(path), "metadata": metadata}, action_mode,
        ))
    return variants


def extra_tables(frame: pd.DataFrame, output: Path) -> None:
    variant_info = frame[["variant", "algorithm", "training_seed"]].drop_duplicates()
    by_seed = summarize(frame.assign(algorithm=frame["variant"]), record_actions=True).rename(
        columns={"algorithm": "variant"}
    ).merge(variant_info, on="variant", validate="many_to_one")
    by_seed.to_csv(output / "seed_summary.csv", index=False, encoding="utf-8-sig")
    frame.loc[frame["truncated"]].to_csv(output / "truncated_episodes.csv", index=False, encoding="utf-8-sig")
    choices = []
    for row in frame.itertuples(index=False):
        for column, kind in ((row.action_counts, "action"), (row.node_counts, "node_id")):
            choices.extend({"load": row.load, "sequence_id": row.sequence_id, "algorithm": row.algorithm,
                            "variant": row.variant, "kind": kind, "index": idx, "count": count}
                           for idx, count in column.items())
    pd.DataFrame(choices).to_csv(output / "action_choices.csv", index=False, encoding="utf-8-sig")
    frame = frame.copy()
    frame[list(PAIR_METRICS)] = frame[list(PAIR_METRICS)].apply(pd.to_numeric)
    pairs = []
    for load, subset in [("overall", frame), *frame.groupby("load", sort=False)]:
        groups = [(label, group.groupby("sequence_id")[list(PAIR_METRICS)].mean(), group["truncated"].any())
                  for label, group in subset.groupby("algorithm", sort=False)]
        for (reference, first_mean, first_truncated), (algorithm, second_mean, second_truncated) in combinations(groups, 2):
            for metric in PAIR_METRICS:
                differences = second_mean[metric] - first_mean[metric]
                if metric in (*QUALITY, *DQN_QUALITY) and (first_truncated or second_truncated):
                    differences = differences.iloc[:0]
                pairs.append({
                    "load": load, "reference": reference, "algorithm": algorithm, "metric": metric,
                    "mean_difference": differences.mean(), "sequence_std": differences.std(),
                    "pair_count": differences.count(), "sequence_count": len(first_mean),
                })
    pd.DataFrame(pairs).to_csv(output / "paired.csv", index=False, encoding="utf-8-sig")


def evaluate(
    variants: list[Variant], data_dir: Path, split: str, output: Path, limit: int | None, workers: int,
) -> None:
    directory = data_dir / split
    records = read_split(directory, limit)
    frame = run_batch(records, variants, output, split=split,
                      data_manifest=directory / "manifest.json", record_actions=True, workers=workers)
    extra_tables(frame, output)


def validate(args: argparse.Namespace) -> None:
    mode = read_json(args.run_dir / "runs.json")["mode"]
    limit = load_config("dqn")["comparison_modes"][mode]["validation_per_load"]
    entries = checkpoint_entries(args.run_dir, args.data_dir)
    evaluate(load_variants(entries), args.data_dir, "validation", args.output, limit, args.workers)
    from experiments.dqn_plots import save_learning_curves

    save_learning_curves(entries, args.output, {key: value[2] for key, value in CANDIDATES.items()})


def freeze(args: argparse.Namespace) -> None:
    entries = checkpoint_entries(args.run_dir, args.data_dir, args.candidate)
    expected_seeds = sorted(selected_seeds("full", None))
    for candidate in args.candidate:
        if sorted(row["seed"] for row in entries if row["candidate"] == candidate) != expected_seeds:
            raise ValueError(f"{candidate} requires completed runs for seeds {expected_seeds}")
    experiment = load_config("experiment")
    options = {**experiment["splits"]["test"], "seed": load_config("dqn")["heldout_seed"]}
    if options["seed"] in {split["seed"] for split in experiment["splits"].values()}:
        raise ValueError("The held-out seed must be independent of all existing splits")
    plan = {"mode": read_json(args.run_dir / "runs.json")["mode"], "split": HELDOUT, "split_options": options,
            "experiment": experiment, "nodes": [asdict(node) for node in load_nodes()], "entries": entries}
    if plan["mode"] != "full":
        raise ValueError("Freeze uses the full decision budget")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def heldout(args: argparse.Namespace) -> None:
    plan = read_json(args.frozen)
    experiment = load_config("experiment")
    expected_options = {**experiment["splits"]["test"], "seed": load_config("dqn")["heldout_seed"]}
    nodes = [asdict(node) for node in load_nodes()]
    if (plan["mode"] != "full" or plan["split"] != HELDOUT or plan["experiment"] != experiment
            or plan["nodes"] != nodes or plan["split_options"] != expected_options):
        raise ValueError("Frozen experiment does not match the current environment and test distribution")
    # Before generating or evaluating held-out tasks, verify every frozen artifact.
    variants = load_variants(plan["entries"])
    manifest = generate_split(args.data_dir, HELDOUT, split_options=plan["split_options"])
    keys = ("seed", "sha256")
    for split in (*SPLITS, PRIORITY_SPLIT):
        path = args.data_dir / split / "manifest.json"
        if path.is_file():
            earlier = read_json(path)["sequences"]
            if any({row[key] for row in earlier} & {row[key] for row in manifest["sequences"]} for key in keys):
                raise ValueError(f"Held-out records overlap {split}")
    evaluate(variants, args.data_dir, HELDOUT, args.output, None, args.workers)
    write_json(args.output / "frozen.json", {**plan, "frozen_sha256": digest(args.frozen)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--mode", choices=("smoke", "quick", "full"), default="smoke")
    training.add_argument("--seed", action="append", type=int)
    training.add_argument("--candidate", choices=CANDIDATES, action="append")
    training.add_argument("--workers", type=int, default=1, help="Independent training processes")
    training.add_argument("--dqn-learning-rate", type=float, help="Override the DQN learning rate for a validation trial")
    training.add_argument("--data-dir", type=Path, default=ROOT / "data")
    training.add_argument("--output", type=Path, required=True)
    training.set_defaults(run=train)
    for command, handler in (("validate", validate), ("freeze", freeze), ("heldout", heldout)):
        stage = commands.add_parser(command)
        stage.add_argument("--data-dir", type=Path, default=ROOT / "data")
        stage.add_argument("--output", type=Path, required=True)
        if command in ("validate", "heldout"):
            stage.add_argument("--workers", type=int, default=1, help="Independent evaluation processes")
        if command == "heldout":
            stage.add_argument("--frozen", type=Path, required=True)
        else:
            stage.add_argument("--run-dir", type=Path, required=True)
        if command == "freeze":
            stage.add_argument("--candidate", choices=CANDIDATES, action="append", required=True)
        stage.set_defaults(run=handler)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
