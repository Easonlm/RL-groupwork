"""合并有相同序列与权重的候选结果，按同窗口传统规则筛选。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from experiments.common import read_json, write_json
from experiments.evaluate import rule_variants
from experiments.generate_data import PRIORITY_SPLIT, SequenceRecord, digest, read_split
from experiments.validate_priority import METRICS, SEEDS, evaluate_policy, summarize_validation
from scheduler.settings import ROOT, load_config

RULES = ("FCFS", "SJF", "Aging")
WINDOWS = (20, 40)
# SJF 与 Top-1 + 预计最快节点等价。该配置在每个窗口只作为规则基线计一次。
CANDIDATES = ("PPO-W20", "PPO-Top1-W20", "PPO-Top2-W20", "PPO-Top4-W20", "Balance-W20",
              "PPO-Top1-W40", "Balance-W40")
P95_INCREASE_LIMIT = 0.05
TURNAROUND_REDUCTION_TARGET = 0.10
KEYS = ["sequence_id", "strategy", "training_seed"]
CONTEXT = ["load", "sequence_sha256", "model_version", "truncated", "unfinished_ratio",
           "short_count", "long_count", *METRICS]


def additional_rule_runs(records: list[SequenceRecord], rule: str, window: int) -> list[dict[str, Any]]:
    alpha = load_config("experiment")["aging_alpha"]
    variant = next(item for item in rule_variants(alpha) if item.algorithm == rule)
    rows = evaluate_policy(records, variant.policy, f"{rule}-W{window}", None, variant.model_version,
                           window=window)
    for row in rows:
        row["window"] = window
        row["source"] = "rule_replay"
    return rows


def import_candidates(
    priority_dir: Path, nodes_dir: Path, manifest_hash: str, config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    metadata = [read_json(directory / "experiment.json") for directory in (priority_dir, nodes_dir)]
    if any(item["data_manifest_sha256"] != manifest_hash or item["eval_config"] != config for item in metadata):
        raise ValueError("前两轮实验的数据或仿真配置不同")
    models = metadata[0]["models"]
    if models != metadata[1]["models"] or {item["seed"] for item in models} != set(SEEDS):
        raise ValueError("前两轮实验的模型或种子不同")
    if any(digest(ROOT / item["path"]) != item["sha256"] for item in models):
        raise ValueError("冻结模型校验失败")

    priority, nodes = (
        pd.read_csv(directory / "episode_metrics.csv", dtype={"training_seed": "Int64"})
        for directory in (priority_dir, nodes_dir)
    )
    priority["window"] = 20
    priority["strategy"] = priority["strategy"] + "-W20"
    duplicated = ("SJF-W20", "PPO-Top1-W20")
    shared = [table.loc[table["strategy"].isin(duplicated), KEYS + CONTEXT]
              .sort_values(KEYS).reset_index(drop=True) for table in (priority, nodes)]
    pd.testing.assert_frame_equal(*shared, check_exact=False, rtol=1e-12, atol=1e-12)
    columns = KEYS + CONTEXT + ["window", "source"]
    priority = priority.loc[~priority["strategy"].isin(duplicated)].assign(source=PRIORITY_SPLIT)
    nodes = nodes.assign(source="validation_nodes")
    return pd.concat([priority[columns], nodes[columns]], ignore_index=True), models


def screen(summary: pd.DataFrame, *, candidates: tuple[str, ...] = CANDIDATES) -> pd.DataFrame:
    """先按完成率和 P95 过滤，再对通过者判定周转目标。"""
    results = []
    for (load, window), group in summary.groupby(["load", "window"], sort=False):
        rules = group[group["strategy"].isin(f"{rule}-W{window}" for rule in RULES)]
        if (len(rules) != len(RULES) or rules[["p95_wait", "mean_turnaround"]].isna().any().any()
                or rules["truncated"].any() or rules["unfinished_ratio"].gt(0).any()):
            raise ValueError(f"{load} / 窗口 {window} 缺少完整的传统规则基线")
        best_p95 = rules.sort_values(["p95_wait", "strategy"]).iloc[0]
        best_turn = rules.sort_values(["mean_turnaround", "strategy"]).iloc[0]
        p95_cap = (1 + P95_INCREASE_LIMIT) * best_p95["p95_wait"]
        turn_cap = (1 - TURNAROUND_REDUCTION_TARGET) * best_turn["mean_turnaround"]

        for _, row in group[group["strategy"].isin(candidates)].iterrows():
            p95, turn = row["p95_wait"], row["mean_turnaround"]
            incomplete = bool(row["truncated"] or row["unfinished_ratio"] > 0)
            gate_pass = bool(not incomplete and pd.notna(p95) and p95 <= p95_cap)
            turn_pass = bool(pd.notna(turn) and turn <= turn_cap) if gate_pass else None
            if incomplete:
                status = "incomplete"
            elif not gate_pass:
                status = "p95"
            else:
                status = "qualified" if turn_pass else "turnaround"
            results.append({
                "load": load, "window": int(window), "strategy": row["strategy"],
                "runs": row["runs"], "sequences": row["sequences"], "truncated": row["truncated"],
                "unfinished_ratio": row["unfinished_ratio"], "p95_wait": p95,
                "best_p95_rule": best_p95["strategy"], "best_p95_wait": best_p95["p95_wait"], "p95_limit": p95_cap,
                "p95_change_pct": 100 * (p95 / best_p95["p95_wait"] - 1) if best_p95["p95_wait"] else None,
                "p95_gap_to_limit": p95 - p95_cap, "passes_completion_and_p95": gate_pass,
                "mean_turnaround": turn, "best_turnaround_rule": best_turn["strategy"],
                "best_mean_turnaround": best_turn["mean_turnaround"], "turnaround_limit": turn_cap,
                "turnaround_improvement_pct": 100 * (1 - turn / best_turn["mean_turnaround"]),
                "turnaround_gap_to_target": turn - turn_cap, "passes_turnaround": turn_pass,
                "qualified": bool(gate_pass and turn_pass), "status": status,
            })
    return pd.DataFrame(results)


def verify_pairs(
    frame: pd.DataFrame, records: list[SequenceRecord], versions: dict[int, str],
) -> None:
    observed = Counter((row.sequence_id, row.strategy, None if pd.isna(row.training_seed) else int(row.training_seed))
                       for row in frame.itertuples())
    strategies = (*CANDIDATES, *(f"{rule}-W{window}" for rule in RULES for window in WINDOWS))
    expected = {(record.sequence_id, strategy, seed): 1 for record in records for strategy in strategies
                for seed in (SEEDS if strategy.startswith("PPO") else (None,))}
    if observed != expected:
        raise ValueError("序列、策略、窗口或种子配对不完整")
    by_id = {record.sequence_id: record for record in records}
    for row in frame.itertuples():
        record = by_id[row.sequence_id]
        seed = None if pd.isna(row.training_seed) else int(row.training_seed)
        if (row.load != record.load or row.sequence_sha256 != record.sha256
                or row.model_version != versions.get(seed, "rule-v1")
                or row.short_count + row.long_count != len(record.tasks)
                or row.window != int(row.strategy.rsplit("-W", 1)[1])):
            raise ValueError(f"{row.sequence_id} / {row.strategy} 的数据、模型或配置不匹配")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "validation_selection")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正")
    if args.output.exists():
        parser.error(f"输出目录已存在：{args.output}。请用 --output 选择新目录。")

    data = ROOT / "data" / PRIORITY_SPLIT
    records = read_split(data)
    manifest_hash = digest(data / "manifest.json")
    config = load_config("experiment")
    dirs = (ROOT / "results" / PRIORITY_SPLIT, ROOT / "results" / "validation_nodes")
    frame, models = import_candidates(*dirs, manifest_hash, config)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(additional_rule_runs, records, rule, window)
                for window in WINDOWS for rule in ("FCFS", "Aging")]
        rule_rows = [row for job in jobs for row in job.result()]
    rules = pd.DataFrame(rule_rows).astype({"training_seed": "Int64"})
    frame = pd.concat([frame, rules], ignore_index=True)
    frame["window"] = frame["window"].astype(int)
    verify_pairs(frame, records, {item["seed"]: item["sha256"] for item in models})
    pairs = tuple((candidate, f"{rule}-W{candidate.rsplit('-W', 1)[1]}")
                  for candidate in CANDIDATES for rule in RULES)
    summary, comparison = summarize_validation(frame, pairs=pairs)
    summary["window"] = summary["strategy"].str.rsplit("-W", n=1).str[1].astype(int)
    decision = screen(summary)

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "experiment.json", {
        "data": str(data.relative_to(ROOT)), "data_manifest_sha256": manifest_hash,
        "models": models, "eval_config": config, "runs": len(frame),
        "reused_runs": len(frame) - len(rule_rows), "new_rule_runs": len(rule_rows),
        "source_sha256": {str((directory / filename).relative_to(ROOT)): digest(directory / filename)
                          for directory in dirs for filename in ("experiment.json", "episode_metrics.csv")},
        "within_window": True, "p95_limit_increase": P95_INCREASE_LIMIT,
        "turnaround_target_reduction": TURNAROUND_REDUCTION_TARGET,
    })
    for name, table in (("episode_metrics", frame), ("selection_summary", summary),
                        ("paired_comparison", comparison), ("screening", decision)):
        table.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(decision.loc[decision["load"].isin(("overall", "high")),
                       ["load", "strategy", "p95_change_pct", "turnaround_improvement_pct", "status"]].to_string(index=False))
    print(f"Saved {len(frame)} paired runs to {args.output}")


if __name__ == "__main__":
    main()
