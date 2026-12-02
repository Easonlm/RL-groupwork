"""核对单变量训练对照，冻结 PPO-81 混合策略并评估独立测试。"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from experiments.common import read_json, write_json
from experiments.dqn_comparison import checkpoint_entries, extra_tables
from experiments.evaluate import Variant, model_variant, rule_variants, run_batch
from experiments.generate_data import digest, generate_split, read_split
from experiments.ppo81_hybrid import (
    BASELINES as RULES, BOOTSTRAP, CASES, METRICS, SOURCES, HybridPPO, protocol as prior_protocol, verify_weights,
)
from experiments.prepare_ppo81_data384 import ADDITION_SEED, TRAIN_PER_LOAD
from scheduler.settings import LOADS, ROOT

SPLIT = "ppo81_train384_test"
TEST_SEED = 14717
EXPANDED = "PPO-Age-384"
PRIOR = CASES[0]["label"]
BASELINES = (PRIOR, *RULES)
EVAL_SOURCES = (*SOURCES, "experiments/prepare_ppo81_data384.py", "experiments/evaluate_ppo81_data384.py",
                "experiments/train.py", "experiments/validation.py", "experiments/dqn_comparison.py")


def protocol() -> dict[str, Any]:
    previous = prior_protocol()
    return {
        "candidate": EXPANDED, "baselines": list(BASELINES), "seeds": previous["seeds"],
        "inference_mask": CASES[0], "training_policy": "original PPO-81 resource feasibility mask",
        "selection": ["overall_unfinished_ratio", "overall_cost_per_task", "earliest_step"],
        "primary_load": "high", "secondary_load": "overall", "metrics": list(METRICS),
        "bootstrap": BOOTSTRAP, "paired_unit": "sequence, with the three PPO seeds averaged within sequence",
        "expanded_training_per_load": TRAIN_PER_LOAD, "training_addition_seed": ADDITION_SEED,
        "split": SPLIT, "split_options": {**previous["experiment"]["splits"]["test"], "seed": TEST_SEED},
        "experiment": previous["experiment"], "nodes": previous["nodes"],
        "source_sha256": {name: digest(ROOT / name) for name in EVAL_SOURCES},
    }


def reproduce_selection(path: Path, sequence_ids: list[str], config: dict[str, Any]) -> tuple[int, tuple[float, ...]]:
    entries = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            entries[int(row["step"])].append(row)
    expected = list(range(config["eval_every"], config["steps"] + 1, config["eval_every"]))
    if expected[-1] != config["steps"]:
        expected.append(config["steps"])
    if (sorted(entries) != expected
            or any([row["sequence_id"] for row in rows] != sequence_ids for rows in entries.values())):
        raise ValueError(f"Incomplete development evaluations: {path}")
    scores = {
        step: tuple(float(np.mean([float(row[key]) for row in rows]))
                    for key in ("unfinished_ratio", "cost_per_task"))
        for step, rows in entries.items()
    }
    best = min(scores, key=lambda step: (scores[step], step))
    return best, scores[best]


def audit_training(
    run_dir: Path, data_dir: Path, train_data_dir: Path, previous: dict[str, Any], plan: dict[str, Any],
) -> list[dict[str, Any]]:
    original_dir, extended_dir = data_dir / "train", train_data_dir / "train"
    original, extended = read_split(original_dir), read_split(extended_dir)
    manifest = read_json(extended_dir / "manifest.json")
    if (extended[:len(original)] != original
            or Counter(r.load for r in extended) != dict.fromkeys(LOADS, TRAIN_PER_LOAD)
            or manifest["original_train_sha256"] != digest(original_dir / "manifest.json")
            or manifest["added_training"] != {"seed": ADDITION_SEED, "per_load": 72}
            or manifest["workload"] != plan["experiment"]["workload"] or manifest["nodes"] != plan["nodes"]
            or digest(train_data_dir / "validation/manifest.json") != digest(data_dir / "validation/manifest.json")
            or read_split(train_data_dir / "validation") != read_split(data_dir / "validation")):
        raise ValueError("The training expansion or development split differs from the intended single-variable design")
    old_metadata = {entry["seed"]: read_json(Path(entry["path"]).with_name("metadata.json"))
                    for entry in previous["entries"]}
    entries = checkpoint_entries(run_dir, train_data_dir, ["ppo81"])
    verify_weights(entries, plan)
    sequence_ids = [record.sequence_id for record in read_split(data_dir / "validation")]
    for entry in entries:
        path = Path(entry["path"]).parent
        meta = read_json(path / "metadata.json")
        old = old_metadata[entry["seed"]]
        if (meta["mode"] != "full" or meta["training_config"] != old["training_config"]
                or meta["parameter_counts"] != old["parameter_counts"] or "mask_policy" in meta
                or meta["data"]["train"]["sequences"] != [record.sequence_id for record in extended]
                or meta["data"]["validation"] != old["data"]["validation"]):
            raise ValueError(f"Training settings other than the expanded data differ: {path}")
        step, key = reproduce_selection(path / "validation.csv", sequence_ids, meta["training_config"])
        if (step, key) != (meta["best_step"], (meta["best_validation_unfinished_ratio"],
                                                meta["best_validation_cost_per_task"])):
            raise ValueError(f"Selected checkpoint does not match the original development criterion: {path}")
    return entries


def freeze(args: argparse.Namespace) -> None:
    if (args.data_dir / SPLIT / "manifest.json").exists():
        raise FileExistsError("Use the existing frozen plan for exact replay")
    plan = protocol()
    previous = read_json(args.prior_plan)
    if any(previous.get(key) != value for key, value in prior_protocol().items()):
        raise ValueError("The prior hybrid plan or its implementation changed")
    verify_weights(previous["entries"], plan)
    paths = sorted(args.data_dir.rglob("manifest.json"))
    if any(read_json(path).get("split_options", {}).get("seed") == TEST_SEED for path in paths):
        raise ValueError("The independent generator seed is already in use")
    plan.update(
        expanded=audit_training(args.run_dir, args.data_dir, args.train_data_dir, previous, plan),
        previous=previous["entries"], prior_plan_path=str(args.prior_plan.resolve()),
        prior_plan_sha256=digest(args.prior_plan),
        earlier_manifests={path.relative_to(args.data_dir).as_posix(): digest(path) for path in paths},
    )
    args.frozen.parent.mkdir(parents=True, exist_ok=True)
    with args.frozen.open("x", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Froze the expanded and original PPO-81 checkpoints: {args.frozen}", flush=True)


def variants_from_plan(plan: dict[str, Any]) -> list[Variant]:
    config = plan["experiment"]
    variants = [v for v in rule_variants(config["aging_alpha"]) if v.algorithm in RULES]
    for label, key in ((PRIOR, "previous"), (EXPANDED, "expanded")):
        for entry in plan[key]:
            base = model_variant(Path(entry["path"]))
            variants.append(replace(
                base, algorithm=label, variant=f"{label}-seed{base.seed}",
                policy=HybridPPO(base.policy, CASES[0], config),
                provenance={**base.provenance, "policy": CASES[0], "training_sequences": 384 if key == "expanded" else 96},
            ))
    return variants


def paired_results(frame: pd.DataFrame, output: Path) -> None:
    rows = []
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    for load, subset in (("high", frame[frame["load"] == "high"]), ("overall", frame)):
        grouped = subset.groupby(["algorithm", "sequence_id"])[list(METRICS)].mean()
        count = subset["sequence_id"].nunique()
        sample = rng.integers(count, size=(BOOTSTRAP["resamples"], count))
        for candidate, baselines in ((EXPANDED, BASELINES), (PRIOR, RULES)):
            for baseline in baselines:
                truncated = subset.loc[subset["algorithm"].isin((baseline, candidate)), "truncated"].any()
                for metric in METRICS:
                    first, second = grouped.loc[baseline, metric], grouped.loc[candidate, metric]
                    difference = second - first
                    stats: dict[str, Any] = {"pair_count": 0}
                    if (metric == "completion_rate" or not truncated) and difference.notna().all():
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
    if digest(Path(plan["prior_plan_path"])) != plan["prior_plan_sha256"]:
        raise ValueError("The source hybrid plan changed")
    verify_weights(plan["expanded"], plan)
    verify_weights(plan["previous"], plan)
    earlier_seeds, earlier_hashes = set(), set()
    for relative, checksum in plan["earlier_manifests"].items():
        path = args.data_dir / relative
        if digest(path) != checksum:
            raise ValueError(f"Existing split changed: {path}")
        for row in read_json(path)["sequences"]:
            earlier_seeds.add(row["seed"])
            earlier_hashes.add(row["sha256"])
    torch.set_num_threads(1)
    variants = variants_from_plan(plan)
    manifest = generate_split(args.data_dir, SPLIT, split_options=plan["split_options"])
    if any(row["seed"] in earlier_seeds or row["sha256"] in earlier_hashes for row in manifest["sequences"]):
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
    for name, fn in (("freeze", freeze), ("heldout", heldout)):
        stage = phases.add_parser(name)
        stage.add_argument("--data-dir", type=Path, default=ROOT / "data")
        stage.add_argument("--frozen", type=Path, required=True)
        if name == "freeze":
            stage.add_argument("--run-dir", type=Path, required=True)
            stage.add_argument("--train-data-dir", type=Path, default=ROOT / "data/ppo81_train384")
            stage.add_argument("--prior-plan", type=Path, default=ROOT / "results/ppo81_hybrid/frozen.json")
        else:
            stage.add_argument("--output", type=Path, required=True)
        stage.set_defaults(run=fn)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
