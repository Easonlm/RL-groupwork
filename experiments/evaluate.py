"""在固定序列上配对评估规则与 PPO，输出指标和完整事件记录。"""
import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from algorithms.aging import Aging
from algorithms.base import Policy
from algorithms.fcfs import FCFS
from algorithms.sjf import SJF
from experiments.common import make_env, read_json, write_json
from experiments.generate_data import SequenceRecord, digest, read_split
from experiments.metrics import compare_rules, run_episode, summarize
from scheduler.environment import ActionMode
from scheduler.node import NodeSpec
from scheduler.settings import ROOT, load_config, load_nodes


@dataclass(slots=True)
class Variant:
    algorithm: str
    variant: str
    policy: Policy
    model_version: str
    seed: int | None = None
    training_seconds: float | None = None
    include_backlog: bool = True
    provenance: dict[str, Any] | None = None
    action_mode: ActionMode = "joint"


def rule_variants(alpha: float) -> list[Variant]:
    return [
        Variant(name, name, policy, "rule-v1")
        for name, policy in (("FCFS", FCFS()), ("SJF", SJF()), ("Aging", Aging(alpha)))
    ]


def model_variant(path: Path) -> Variant:
    import torch

    from algorithms.ppo import PPOPolicy

    metadata_path = path.with_name("metadata.json")
    metadata = read_json(metadata_path) if metadata_path.is_file() else {}
    version = digest(path)
    if path.name in metadata.get("model_sha256", {}) and version != metadata["model_sha256"][path.name]:
        raise ValueError(f"{path} 与模型元数据校验值不同")
    torch.set_num_threads(1)
    model = PPOPolicy.load(path)
    # 没有训练元数据的模型仍可按维度识别是否包含后备队列。
    limit = load_config("experiment")["candidate_limit"]
    full_size = 5 * (limit + len(load_nodes())) + 1
    include = metadata.get("include_backlog", model.model.observation_space.shape == (full_size,))
    seed = metadata.get("seed")
    mode = metadata.get("action_mode", "task" if model.model.action_space.n == limit + 1 else "joint")
    label = "PPO" if include else "PPO-no-backlog"
    if mode == "task":
        label += "-21"
    variant = f"{label}-seed{seed}" if seed is not None else f"{label}-{version[:12]}"
    provenance = {"model_path": str(path), "metadata": metadata}
    return Variant(label, variant, model, version, seed,
                   metadata.get("training_seconds_including_validation"), include, provenance, mode)


def formal_models(model_dir: Path) -> list[Path]:
    seeds = load_config("training")["training_seeds"]
    paths = []
    for seed in seeds:
        prefix = f"full_backlog_seed{seed}"
        candidates = [path for path in model_dir.glob(prefix + "*/best_model.zip")
                      if path.parent.name == prefix or path.parent.name.startswith(prefix + "_r")]
        if candidates:
            paths.append(max(candidates, key=lambda path: path.stat().st_mtime_ns))
    if paths and len(paths) != len(seeds):
        raise ValueError("正式 PPO 模型数量与训练种子配置不同。可用 --model 显式选择已有模型。")
    return paths


def evaluate_variant(
    variant: Variant, *, records: list[SequenceRecord], nodes: tuple[NodeSpec, ...], config: dict[str, Any],
    detail: Path, split: str, record_actions: bool,
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        env = make_env(nodes, record.tasks, config, include_backlog=variant.include_backlog,
                       action_mode=variant.action_mode)
        if variant.provenance is not None:
            variant.policy.check_spaces(env)
        episode = run_episode(env, variant.policy, record_actions=record_actions)
        env.close()
        metrics = {
            "split": split, "load": record.load, "sequence_id": record.sequence_id,
            "sequence_seed": record.seed, "sequence_sha256": record.sha256,
            "algorithm": variant.algorithm, "variant": variant.variant,
            "model_version": variant.model_version, "training_seed": variant.seed,
            "training_seconds": variant.training_seconds,
            **episode.metrics,
        }
        base = f"{variant.variant}__{record.sequence_id}"
        pd.DataFrame(episode.tasks).to_csv(detail / f"{base}.tasks.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(episode.events, columns=["time", "kind", "task_id", "node_id", "queue_length"]).to_csv(
            detail / f"{base}.events.csv", index=False, encoding="utf-8-sig")
        write_json(detail / f"{base}.json", {"metrics": metrics, "tasks": episode.tasks, "events": episode.events})
        rows.append(metrics)
    return rows


def evaluate_saved_variant(
    spec: dict[str, Any], *, aging_alpha: float, evaluate: Callable[[Variant], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    provenance = spec["provenance"]
    if provenance is None:
        policy = next(rule.policy for rule in rule_variants(aging_alpha) if rule.variant == spec["variant"])
    else:
        import torch

        torch.set_num_threads(1)
        path = Path(provenance["model_path"])
        if digest(path) != spec["model_version"]:
            raise ValueError(f"Checkpoint changed: {path}")
        if path.suffix == ".pt":
            from algorithms.dqn import DQNPolicy

            policy = DQNPolicy.load(path)
        else:
            from algorithms.ppo import PPOPolicy

            policy = PPOPolicy.load(path)
    return evaluate(Variant(policy=policy, **spec))


def run_batch(
    records: list[SequenceRecord], variants: list[Variant], output: Path, *,
    split: str, data_manifest: Path, record_actions: bool = False, workers: int = 1,
) -> pd.DataFrame:
    nodes = load_nodes()
    config = load_config("experiment")
    if len({item.variant for item in variants}) != len(variants):
        raise ValueError("同一算法的训练种子或模型版本不能重复")
    if not variants or workers < 1:
        raise ValueError("至少需要一个评估策略和一个进程")
    workers = min(workers, len(variants))
    from scheduler.generator import calibrated_capacity

    # 同维度但物理参数不同的模型也可能不兼容。
    for variant in variants:
        metadata = (variant.provenance or {}).get("metadata", {})
        original = metadata.get("experiment", {})
        if (metadata.get("nodes", [asdict(n) for n in nodes]) != [asdict(n) for n in nodes]
                or any(original.get(key, config[key]) != config[key] for key in ("candidate_limit", "normalization"))):
            raise ValueError(f"{variant.variant} 的节点或观测配置与当前实验不同")

    output.mkdir(parents=True, exist_ok=False)
    detail = output / "episodes"
    detail.mkdir()
    manifest = {
        "split": split, "data_manifest": str(data_manifest), "data_sha256": digest(data_manifest),
        "config": config, "nodes": [asdict(node) for node in nodes],
        "evaluation_workers": workers,
        "workload_capacity": calibrated_capacity(nodes, config["workload"]),
        "variants": [{"algorithm": v.algorithm, "variant": v.variant, "model_version": v.model_version,
                      "training_seed": v.seed, "training_seconds": v.training_seconds,
                      "include_backlog": v.include_backlog, "action_mode": v.action_mode,
                      "provenance": v.provenance} for v in variants],
    }
    write_json(output / "experiment.json", manifest)
    evaluate = partial(evaluate_variant, records=records, nodes=nodes, config=config, detail=detail,
                       split=split, record_actions=record_actions)
    if workers == 1:
        rows = [row for variant in variants for row in evaluate(variant)]
    else:
        specs = [{key: value for key, value in item.items() if key != "training_seed"}
                 | {"seed": item["training_seed"]} for item in manifest["variants"]]
        replay = partial(evaluate_saved_variant, aging_alpha=config["aging_alpha"], evaluate=evaluate)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = [row for chunk in pool.map(replay, specs) for row in chunk]
    write_json(output / "metrics.json", rows)
    frame = pd.DataFrame(rows)
    summary = summarize(frame, record_actions=record_actions)
    comparison = compare_rules(frame, summary)
    for name, table in (("metrics", frame), ("summary", summary), ("comparison", comparison)):
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    from visualization.plots import save_comparison_png

    save_comparison_png(summary, output / "comparison.png")
    print(summary.loc[summary["load"] == "overall",
                      ["algorithm", "run_count", "truncated_runs", "mean_turnaround", "p95_wait"]].to_string(index=False))
    print(f"Saved {len(rows)} runs to {output}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test", "generalization"), default="test")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--model", type=Path, action="append")
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--limit-per-load", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rules_only and args.model:
        parser.error("--rules-only 和 --model 不可同时使用")
    if args.limit_per_load is not None and args.limit_per_load < 1:
        parser.error("--limit-per-load 必须为正")
    model_paths = [] if args.rules_only else args.model or formal_models(args.model_dir)
    if not model_paths and not args.rules_only:
        print("没有正式 PPO 模型，本次只评估传统规则。用 --model 指定已有模型。")
    config = load_config("experiment")
    variants = rule_variants(config["aging_alpha"]) + [model_variant(path) for path in model_paths]
    directory = args.data_dir / args.split
    output = args.output or ROOT / "results" / f"evaluate_{args.split}"
    try:
        run_batch(read_split(directory, args.limit_per_load), variants, output,
                  split=args.split, data_manifest=directory / "manifest.json")
    except FileExistsError:
        parser.error(f"输出目录已存在：{output}。请用 --output 选择新目录。")


if __name__ == "__main__":
    main()
