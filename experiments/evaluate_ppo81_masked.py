"""核验开发集选模、冻结两组 PPO-81 权重并配对评估独立测试。"""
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
from experiments.dqn_comparison import extra_tables
from experiments.evaluate import Variant, model_variant, rule_variants, run_batch
from experiments.generate_data import digest, generate_split, read_split
from experiments.ppo81_hybrid import (
    BASELINES as RULES, BOOTSTRAP, CASES, METRICS, SEEDS, SOURCES, HybridPPO,
    protocol as prior_protocol, verify_weights,
)
from experiments.train_ppo81_masked import (
    HIGH_COLUMNS, MASK, SELECTION, TRAIN_SOURCES, checkpoint_scores, training_protocol,
)
from scheduler.settings import LOADS, ROOT

SPLIT = "ppo81_masked_test"
TEST_SEED = 12037
TRAINED = "PPO-Age-Trained"
PRIOR = CASES[0]["label"]
BASELINES = (PRIOR, *RULES)
EVAL_SOURCES = (*SOURCES, *TRAIN_SOURCES, "experiments/evaluate_ppo81_masked.py")


def experiment_protocol() -> dict[str, Any]:
    previous = prior_protocol()
    return {
        "candidate": TRAINED, "baselines": list(BASELINES), "seeds": list(SEEDS), "inference_mask": MASK,
        "training_config": training_protocol("full"), "selection": list(SELECTION),
        "primary_load": "high", "secondary_load": "overall", "metrics": list(METRICS),
        "bootstrap": BOOTSTRAP, "paired_unit": "sequence, with the three PPO seeds averaged within sequence",
        "split": SPLIT, "split_options": {**previous["experiment"]["splits"]["test"], "seed": TEST_SEED},
        "experiment": previous["experiment"], "nodes": previous["nodes"],
        "source_sha256": {name: digest(ROOT / name) for name in EVAL_SOURCES},
    }


def best_on_development(path: Path, sequence_ids: list[str], config: dict[str, Any]) -> tuple[int, tuple[float, ...]]:
    entries = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            entries[int(row["step"])].append({
                **row, **{key: float(row[key]) if row[key] else None for key in ("unfinished_ratio", *HIGH_COLUMNS)},
            })
    expected_steps = list(range(config["eval_every"], config["steps"] + 1, config["eval_every"]))
    if expected_steps[-1] != config["steps"]:
        expected_steps.append(config["steps"])
    if sorted(entries) != expected_steps or any([row["sequence_id"] for row in rows] != sequence_ids
                                                for rows in entries.values()):
        raise ValueError(f"Incomplete development evaluations: {path}")
    scores = {step: checkpoint_scores(rows) for step, rows in entries.items()}
    step = min(scores, key=lambda index: (scores[index], index))
    return step, scores[step]


def trained_entries(run_dir: Path, data_dir: Path, plan: dict[str, Any]) -> list[dict[str, Any]]:
    run_dir = run_dir.resolve()
    training = read_json(run_dir / "training_plan.json")
    runs = read_json(run_dir / "runs.json")
    if (runs["mode"] != "full" or sorted(row["seed"] for row in runs["runs"]) != list(SEEDS)
            or any("model" not in row for row in runs["runs"])
            or training["mode"] != "full" or training["seeds"] != list(SEEDS)
            or training["action_mask"] != MASK or training["selection"] != list(SELECTION)
            or training["training_config"] != plan["training_config"]
            or training["source_sha256"] != {name: plan["source_sha256"][name] for name in TRAIN_SOURCES}
            or any(digest(data_dir / name / "manifest.json") != value
                   for name, value in training["manifests"].items())):
        raise ValueError("The training registry differs from the frozen experiment")
    sequence_ids = [record.sequence_id for record in
                    read_split(data_dir / "validation", plan["training_config"]["validation_per_load"])]
    entries = []
    for row in runs["runs"]:
        path = run_dir / row["model"]
        meta = path.with_name("metadata.json")
        model = read_json(meta)
        if (row["seed"] != model["seed"] or model["training_config"] != plan["training_config"]
                or model["actual_steps"] != plan["training_config"]["steps"]
                or model["mask_policy"] != MASK or model["validation_selection"] != list(SELECTION)
                or model["data"]["validation"]["sequences"] != sequence_ids
                or any(model["data"][name]["manifest_sha256"] != value
                       for name, value in training["manifests"].items())
                or sum(model["training_action_masks"].values()) != model["actual_steps"]):
            raise ValueError(f"Unexpected training metadata: {meta}")
        step, rank = best_on_development(path.with_name("validation.csv"), sequence_ids, plan["training_config"])
        if (step != model["best_step"] or any(
                (value if np.isfinite(value) else None) != model["best_validation_rank"][key]
                for key, value in zip(SELECTION, rank, strict=True))):
            raise ValueError(f"Selected checkpoint does not match the development criterion: {path}")
        entries.append({"candidate": "ppo81", "seed": row["seed"], "path": str(path),
                        "sha256": digest(path), "metadata_sha256": digest(meta)})
    verify_weights(entries, plan)
    return entries


def freeze(args: argparse.Namespace) -> None:
    if (args.data_dir / SPLIT / "manifest.json").exists():
        raise FileExistsError("Use the existing frozen plan to replay this test split")
    plan = experiment_protocol()
    previous = read_json(args.prior_plan)
    if any(previous.get(key) != value for key, value in prior_protocol().items()):
        raise ValueError("The prior hybrid plan or its implementation changed")
    verify_weights(previous["entries"], plan)
    paths = sorted(args.data_dir.glob("*/manifest.json"))
    if any(read_json(path).get("split_options", {}).get("seed") == TEST_SEED for path in paths):
        raise ValueError("The independent generator seed is already in use")
    plan.update(
        trained=trained_entries(args.run_dir, args.data_dir, plan), previous=previous["entries"],
        prior_plan_path=str(args.prior_plan.resolve()), prior_plan_sha256=digest(args.prior_plan),
        earlier_manifests={path.parent.name: digest(path) for path in paths},
    )
    args.frozen.parent.mkdir(parents=True, exist_ok=True)
    with args.frozen.open("x", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Froze the three new checkpoints and the three prior checkpoints: {args.frozen}", flush=True)


def variants_from_plan(plan: dict[str, Any]) -> list[Variant]:
    config = plan["experiment"]
    variants = [v for v in rule_variants(config["aging_alpha"]) if v.algorithm in RULES]
    for label, key in ((PRIOR, "previous"), (TRAINED, "trained")):
        for entry in plan[key]:
            base = model_variant(Path(entry["path"]))
            variants.append(replace(
                base, algorithm=label, variant=f"{label}-seed{base.seed}",
                policy=HybridPPO(base.policy, MASK, config),
                provenance={**base.provenance, "policy": MASK, "trained_with_mask": key == "trained"},
            ))
    return variants


def paired_results(frame: pd.DataFrame, output: Path) -> None:
    rows = []
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    for load, subset in (("high", frame[frame["load"] == "high"]), ("overall", frame)):
        grouped = subset.groupby(["algorithm", "sequence_id"])[list(METRICS)].mean()
        count = subset["sequence_id"].nunique()
        sample = rng.integers(count, size=(BOOTSTRAP["resamples"], count))
        for candidate, baselines in ((TRAINED, BASELINES), (PRIOR, RULES)):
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
    if any(plan.get(key) != value for key, value in experiment_protocol().items()):
        raise ValueError("Frozen experiment or implementation changed")
    if digest(Path(plan["prior_plan_path"])) != plan["prior_plan_sha256"]:
        raise ValueError("The source hybrid plan changed")
    verify_weights(plan["trained"], plan)
    verify_weights(plan["previous"], plan)
    earlier_seeds, earlier_hashes = set(), set()
    for name, checksum in plan["earlier_manifests"].items():
        path = args.data_dir / name / "manifest.json"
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
        step = phases.add_parser(name)
        step.add_argument("--data-dir", type=Path, default=ROOT / "data")
        step.add_argument("--frozen", type=Path, required=True)
        if name == "freeze":
            step.add_argument("--run-dir", type=Path, required=True)
            step.add_argument("--prior-plan", type=Path, default=ROOT / "results/ppo81_hybrid/frozen.json")
        else:
            step.add_argument("--output", type=Path, required=True)
        step.set_defaults(run=fn)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
