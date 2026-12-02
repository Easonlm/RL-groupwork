"""核对只改变 PPO-81 隐藏层宽度的训练，冻结并开展独立配对测试。"""
import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from experiments.common import read_json, write_json
from experiments.dqn_comparison import checkpoint_entries, extra_tables
from experiments.evaluate import Variant, model_variant, rule_variants, run_batch
from experiments.evaluate_ppo81_data384 import reproduce_selection
from experiments.generate_data import digest, generate_split, read_split
from experiments.ppo81_hybrid import (
    BASELINES as RULES, BOOTSTRAP, CASES, METRICS, SEEDS, SOURCES, HybridPPO,
    protocol as prior_protocol, verify_weights,
)
from experiments.train_ppo81_wide import PARAMETERS, TRAIN_SOURCES, WIDTHS, training_protocol
from scheduler.settings import LOADS, ROOT

SPLIT = "ppo81_wide_test"
TEST_SEED = 16127
WIDE = "PPO-Age-Wide"
PRIOR = CASES[0]["label"]
BASELINES = (PRIOR, *RULES)
EVAL_SOURCES = (*SOURCES, *TRAIN_SOURCES, "experiments/evaluate_ppo81_wide.py",
                "experiments/evaluate_ppo81_data384.py", "experiments/dqn_comparison.py")


def protocol() -> dict[str, Any]:
    previous = prior_protocol()
    return {
        "candidate": WIDE, "baselines": list(BASELINES), "seeds": list(SEEDS),
        "training_config": training_protocol("full"), "hidden_sizes": list(WIDTHS), "parameter_counts": PARAMETERS,
        "inference_mask": CASES[0], "training_policy": "original PPO-81 resource feasibility mask",
        "selection": ["overall_unfinished_ratio", "overall_cost_per_task", "earliest_step"],
        "primary_load": "high", "secondary_load": "overall", "metrics": list(METRICS),
        "bootstrap": BOOTSTRAP, "paired_unit": "sequence, with the three PPO seeds averaged within sequence",
        "split": SPLIT, "split_options": {**previous["experiment"]["splits"]["test"], "seed": TEST_SEED},
        "experiment": previous["experiment"], "nodes": previous["nodes"],
        "source_sha256": {name: digest(ROOT / name) for name in EVAL_SOURCES},
    }


def audit_training(run_dir: Path, data_dir: Path, previous: dict[str, Any],
                   plan: dict[str, Any]) -> list[dict[str, Any]]:
    recorded = read_json(run_dir / "training_plan.json")
    manifests = {name: digest(data_dir / name / "manifest.json") for name in ("train", "validation")}
    if (recorded["mode"] != "full" or recorded["seeds"] != list(SEEDS)
            or recorded["training_config"] != plan["training_config"] or recorded["parameter_counts"] != PARAMETERS
            or recorded["manifests"] != manifests
            or recorded["source_sha256"] != {name: plan["source_sha256"][name] for name in TRAIN_SOURCES}):
        raise ValueError("The training registry differs from the intended single-variable design")
    records, development = read_split(data_dir / "train"), read_split(data_dir / "validation")
    if Counter(row.load for row in records) != dict.fromkeys(LOADS, 24) or len(development) != 16:
        raise ValueError("The original training and development sequence counts are required")
    sequence_ids = [record.sequence_id for record in development]
    old_metadata = {entry["seed"]: read_json(Path(entry["path"]).with_name("metadata.json"))
                    for entry in previous["entries"]}
    entries = checkpoint_entries(run_dir, data_dir, ["ppo81"])
    verify_weights(entries, plan)
    for entry in entries:
        path = Path(entry["path"]).parent
        meta = read_json(path / "metadata.json")
        old = old_metadata[entry["seed"]]
        if (meta["mode"] != "full" or meta["training_config"] != plan["training_config"]
                or meta["training_config"] != {**old["training_config"], "hidden_sizes": list(WIDTHS)}
                or meta["parameter_counts"] != PARAMETERS or meta["data"] != old["data"]
                or "mask_policy" in meta):
            raise ValueError(f"Training settings other than the network width differ: {path}")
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
        wide=audit_training(args.run_dir, args.data_dir, previous, plan),
        previous=previous["entries"], prior_plan_path=str(args.prior_plan.resolve()),
        prior_plan_sha256=digest(args.prior_plan),
        earlier_manifests={path.relative_to(args.data_dir).as_posix(): digest(path) for path in paths},
    )
    args.frozen.parent.mkdir(parents=True, exist_ok=True)
    with args.frozen.open("x", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Froze the wide and original PPO-81 checkpoints: {args.frozen}", flush=True)


def variants_from_plan(plan: dict[str, Any]) -> list[Variant]:
    config = plan["experiment"]
    variants = [v for v in rule_variants(config["aging_alpha"]) if v.algorithm in RULES]
    for label, key in ((PRIOR, "previous"), (WIDE, "wide")):
        for entry in plan[key]:
            base = model_variant(Path(entry["path"]))
            variants.append(replace(
                base, algorithm=label, variant=f"{label}-seed{base.seed}",
                policy=HybridPPO(base.policy, CASES[0], config), provenance={**base.provenance, "policy": CASES[0]},
            ))
    return variants


def paired_results(frame: pd.DataFrame, output: Path) -> None:
    rows = []
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    for load, subset in (("high", frame[frame["load"] == "high"]), ("overall", frame)):
        grouped = subset.groupby(["algorithm", "sequence_id"])[list(METRICS)].mean()
        count = subset["sequence_id"].nunique()
        sample = rng.integers(count, size=(BOOTSTRAP["resamples"], count))
        for candidate, baselines in ((WIDE, BASELINES), (PRIOR, RULES)):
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
    verify_weights(plan["wide"], plan)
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
            stage.add_argument("--prior-plan", type=Path, default=ROOT / "results/ppo81_hybrid/frozen.json")
        else:
            stage.add_argument("--output", type=Path, required=True)
        stage.set_defaults(run=fn)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
