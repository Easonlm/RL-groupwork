"""冻结并独立评估两个 PPO-81 混合调度策略。"""
import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from algorithms.ppo import PPOPolicy
from experiments.common import make_env, read_json, write_json
from experiments.dqn_comparison import extra_tables
from experiments.evaluate import Variant, model_variant, rule_variants, run_batch
from experiments.generate_data import digest, generate_split, read_split
from experiments.validate_runtime import SpeedLimitedNodes
from scheduler.environment import ClusterEnv
from scheduler.observation import ActionMask, Observation, OnlineView
from scheduler.settings import LOADS, ROOT, load_config, load_nodes

SPLIT = "ppo81_hybrid_test"
TEST_SEED = 10739
SEEDS = (42, 43, 44)
BASELINES = ("SJF", "Aging")
METRICS = ("completion_rate", "short_mean_wait", "p95_wait", "mean_turnaround")
BOOTSTRAP = {"seed": 20261, "resamples": 10000}
CASES = (
    {"label": "PPO-Age-ETA1", "role": "primary", "task_order": "age_subtraction",
     "task_score": "estimated_duration - 0.05 * waiting", "age_weight": 0.05, "eta_slack": 1},
    {"label": "PPO-Top1-ETA1", "role": "comparison", "task_order": "shortest",
     "task_score": "estimated_duration", "eta_slack": 1},
)
SOURCES = (
    "experiments/ppo81_hybrid.py", "experiments/validate_nodes.py", "experiments/validate_runtime.py",
    "experiments/evaluate.py", "experiments/metrics.py", "experiments/generate_data.py",
    "experiments/common.py", "algorithms/base.py", "algorithms/aging.py", "algorithms/sjf.py",
    "algorithms/ppo.py", "scheduler/environment.py", "scheduler/observation.py", "scheduler/cluster.py",
    "scheduler/generator.py", "scheduler/node.py", "scheduler/task.py",
)


class HybridPPO:
    def __init__(self, base: PPOPolicy, case: dict[str, Any], config: dict[str, Any]) -> None:
        nodes = load_nodes()
        norm = make_env(nodes, (), config).norm
        self.base = base
        self.selector = SpeedLimitedNodes(nodes, norm, ppo=base, slack=case["eta_slack"], long_only=False)
        self.age_weight = case.get("age_weight")

    def check_spaces(self, env: ClusterEnv) -> None:
        self.base.check_spaces(env)

    def select_action(self, observation: Observation, action_mask: ActionMask, view: OnlineView) -> int:
        if self.age_weight is not None:
            width = len(view.nodes)
            placements = action_mask[:-1].reshape(-1, width)
            feasible = np.flatnonzero(placements.any(axis=1))
            if feasible.size:
                # 平局按候选槽顺序解决。只改掩码，PPO 仍接收原始观测。
                task = min(feasible, key=lambda i: view.candidates[i].estimate
                           - self.age_weight * view.candidates[i].waiting)
                allowed = np.zeros_like(action_mask)
                allowed[:-1].reshape(-1, width)[task] = placements[task]
                action_mask = allowed
        return self.selector.select_action(observation, action_mask, view)


def protocol() -> dict[str, Any]:
    config = load_config("experiment")
    if config["candidate_limit"] != 20 or len(load_nodes()) != 4:
        raise ValueError("This protocol uses four nodes and 20 candidate slots")
    return {
        "cases": list(CASES), "seeds": list(SEEDS), "baselines": list(BASELINES),
        "primary_load": "high", "secondary_load": "overall", "metrics": list(METRICS),
        "protocol": "paired by sequence; average three seeds per sequence; bootstrap sequence differences",
        "bootstrap": BOOTSTRAP, "split": SPLIT,
        "split_options": {**config["splits"]["test"], "seed": TEST_SEED},
        "experiment": config, "nodes": [asdict(node) for node in load_nodes()],
        "source_sha256": {name: digest(ROOT / name) for name in SOURCES},
    }


def verify_weights(entries: list[dict[str, Any]], plan: dict[str, Any]) -> None:
    if sorted(entry["seed"] for entry in entries) != list(SEEDS):
        raise ValueError("The three frozen PPO-81 seeds are required")
    for entry in entries:
        path = Path(entry["path"])
        metadata_path = path.with_name("metadata.json")
        metadata = read_json(metadata_path)
        if (digest(path) != entry["sha256"] or digest(metadata_path) != entry["metadata_sha256"]
                or metadata["model_sha256"][path.name] != entry["sha256"]
                or entry["candidate"] != "ppo81" or metadata["seed"] != entry["seed"]
                or metadata["action_mode"] != "joint" or metadata["n_actions"] != 81
                or metadata["experiment"] != plan["experiment"] or metadata["nodes"] != plan["nodes"]
                or metadata["training_config"]["gamma"] != 1.0 or not metadata["include_backlog"]):
            raise ValueError(f"Incompatible frozen PPO-81 checkpoint: {path}")


def freeze(args: argparse.Namespace) -> None:
    if (args.data_dir / SPLIT / "manifest.json").exists():
        raise FileExistsError("This test split already exists. Use its frozen plan for exact replay.")
    plan = protocol()
    entries = [entry for entry in read_json(args.ppo_plan)["entries"] if entry["candidate"] == "ppo81"]
    verify_weights(entries, plan)
    manifests = sorted(args.data_dir.glob("*/manifest.json"))
    if any(read_json(path).get("split_options", {}).get("seed") == TEST_SEED for path in manifests):
        raise ValueError("The test generator seed is already in use")
    plan.update(entries=entries, ppo_plan_path=str(args.ppo_plan.resolve()), ppo_plan_sha256=digest(args.ppo_plan),
                earlier_manifests={path.parent.name: digest(path) for path in manifests})
    args.frozen.parent.mkdir(parents=True, exist_ok=True)
    with args.frozen.open("x", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Frozen two policies and three PPO-81 checkpoints: {args.frozen}", flush=True)


def paired_results(frame: pd.DataFrame, output: Path) -> None:
    rows = []
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    for load, subset in (("high", frame[frame["load"] == "high"]), ("overall", frame)):
        grouped = subset.groupby(["algorithm", "sequence_id"])[list(METRICS)].mean()
        count = subset["sequence_id"].nunique()
        sample = rng.integers(count, size=(BOOTSTRAP["resamples"], count))
        for case in CASES:
            candidate = case["label"]
            incomplete = bool(subset.loc[subset["algorithm"] == candidate, "truncated"].any())
            for baseline in BASELINES:
                either_incomplete = incomplete or bool(subset.loc[subset["algorithm"] == baseline, "truncated"].any())
                for metric in METRICS:
                    first = grouped.loc[baseline, metric]
                    second = grouped.loc[candidate, metric]
                    difference = second - first
                    stats: dict[str, Any] = {"pair_count": 0}
                    if (metric == "completion_rate" or not either_incomplete) and difference.notna().all():
                        values = difference.to_numpy()
                        lo, hi = np.quantile(values[sample].mean(axis=1), [.025, .975])
                        wins = values > 0 if metric == "completion_rate" else values < 0
                        stats = {
                            "pair_count": len(values), "baseline_mean": first.mean(), "candidate_mean": second.mean(),
                            "mean_difference": difference.mean(), "ci95_low": lo, "ci95_high": hi,
                            "candidate_wins": int(wins.sum()), "ties": int((values == 0).sum()),
                        }
                    rows.append({"load": load, "candidate": candidate, "baseline": baseline, "metric": metric,
                                 "sequence_count": count, **stats})
    pd.DataFrame(rows).to_csv(output / "primary_pairs.csv", index=False, encoding="utf-8-sig")


def heldout(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    plan = read_json(args.frozen)
    if any(plan.get(key) != value for key, value in protocol().items()):
        raise ValueError("Frozen experiment or implementation changed")
    if digest(Path(plan["ppo_plan_path"])) != plan["ppo_plan_sha256"]:
        raise ValueError("The source PPO-81 plan changed")
    verify_weights(plan["entries"], plan)
    previous_seeds, previous_hashes = set(), set()
    for name, checksum in plan["earlier_manifests"].items():
        path = args.data_dir / name / "manifest.json"
        if digest(path) != checksum:
            raise ValueError(f"Existing split changed: {path}")
        for row in read_json(path)["sequences"]:
            previous_seeds.add(row["seed"])
            previous_hashes.add(row["sha256"])
    torch.set_num_threads(1)
    config = plan["experiment"]
    variants = [v for v in rule_variants(config["aging_alpha"]) if v.algorithm in BASELINES]
    for entry in plan["entries"]:
        base = model_variant(Path(entry["path"]))
        for case in CASES:
            label = case["label"]
            variants.append(replace(
                base, algorithm=label, variant=f"{label}-seed{base.seed}",
                policy=HybridPPO(base.policy, case, config), provenance={**base.provenance, "policy": case},
            ))
    manifest = generate_split(args.data_dir, SPLIT, split_options=plan["split_options"])
    if any(row["seed"] in previous_seeds or row["sha256"] in previous_hashes for row in manifest["sequences"]):
        raise ValueError("The held-out sequences overlap an earlier split")
    records = read_split(args.data_dir / SPLIT)
    if Counter(r.load for r in records) != dict.fromkeys(LOADS, plan["split_options"]["per_load"]):
        raise ValueError("Unexpected held-out sequence counts")
    print(f"Evaluating {len(variants)} policies against {len(records)} fixed sequences", flush=True)
    with torch.inference_mode():
        frame = run_batch(records, variants, args.output, split=SPLIT,
                          data_manifest=args.data_dir / SPLIT / "manifest.json", record_actions=True)
    expected = {(variant.variant, record.sequence_id): 1 for variant in variants for record in records}
    if Counter(zip(frame["variant"], frame["sequence_id"])) != expected:
        raise RuntimeError("The held-out evaluation is missing paired runs")
    extra_tables(frame, args.output)
    paired_results(frame, args.output)
    write_json(args.output / "frozen.json", {**plan, "frozen_sha256": digest(args.frozen)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name, action in (("freeze", freeze), ("heldout", heldout)):
        stage = phases.add_parser(name)
        stage.add_argument("--data-dir", type=Path, default=ROOT / "data")
        stage.add_argument("--frozen", type=Path, required=True)
        if name == "freeze":
            stage.add_argument("--ppo-plan", type=Path, default=ROOT / "results/dqn_full/frozen.json")
        else:
            stage.add_argument("--output", type=Path, required=True)
        stage.set_defaults(run=action)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
