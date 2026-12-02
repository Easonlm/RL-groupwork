"""Replay the frozen CPU-capacity experiment and summarize paired contrasts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from algorithms.ppo import PPOPolicy
from experiments.common import make_env, read_json, write_json
from experiments.cpu_capacity import DATA, FOCUS, SEEDS, WIDTHS, plan
from experiments.evaluate import rule_variants
from experiments.generate_data import digest, generate_split, read_split
from experiments.metrics import run_episode, summarize
from scheduler.node import NodeSpec
from scheduler.settings import LOADS, ROOT

RULES = ("FCFS", "SJF", "Aging")
PPO = tuple(f"PPO-{width}" for width in WIDTHS)
TRANSFER = tuple(f"PPO-{width}-transfer" for width in WIDTHS)
METRICS = (*FOCUS, "completion_rate", "short_mean_wait", "long_p95_wait")


def audit_checkpoints(output: Path, protocol: dict[str, Any]) -> list[dict[str, Any]]:
    frozen = read_json(output / "frozen.json")
    if protocol != plan() or frozen["plan_sha256"] != digest(output / "plan.json"):
        raise ValueError("Frozen experiment, data or initial weights changed")
    expected = Counter((int(cpu), w, s) for cpu in protocol["capacities"] for w in WIDTHS for s in SEEDS)
    if Counter((r["cpu"], r["width"], r["seed"]) for r in frozen["runs"]) != expected:
        raise ValueError("Frozen checkpoint inventory does not match the factorial design")
    validation_ids = [r.sequence_id for r in read_split(DATA / "validation")]
    for r in frozen["runs"]:
        path = output / r["model"]
        rows = pd.read_csv(path.with_name("validation.csv"))
        groups = list(rows.groupby("step"))
        scores = {step: (float(np.mean(group["unfinished_ratio"])), float(np.mean(group["cost_per_task"])))
                  for step, group in groups}
        selected = min(scores, key=lambda step: (scores[step], step))
        if (digest(path) != r["sha256"] or r["actual_steps"] != protocol["extra_steps"]
                or list(scores) != protocol["validation_steps"]
                or any(group["sequence_id"].tolist() != validation_ids for _, group in groups)
                or selected != r["best_step"]):
            raise ValueError(f"Frozen validation or model audit failed: {path}")
    return frozen["runs"]


def heldout_split(output: Path, protocol: dict[str, Any]) -> Path:
    directory = output / "data" / protocol["test_split"]
    split = generate_split(directory.parent, directory.name, split_options=protocol["test_options"])
    entries = [r for manifest in DATA.rglob("manifest.json") for r in read_json(manifest)["sequences"]]
    prior_seeds = {r["seed"] for r in entries}
    prior_hashes = {r["sha256"] for r in entries}
    if any(r["seed"] in prior_seeds or r["sha256"] in prior_hashes for r in split["sequences"]):
        raise ValueError("Held-out sequences overlap existing project data")
    if Counter(r["load"] for r in split["sequences"]) != dict.fromkeys(LOADS, protocol["test_options"]["per_load"]):
        raise ValueError("Held-out workload distribution differs from the experimental design")
    return directory


def evaluate_cell(
    cpu: int, algorithm: str, seed: int | None, model_path: Path | None, checksum: str | None,
    nodes: list[dict[str, Any]], config: dict[str, Any], test_dir: Path,
) -> list[dict[str, Any]]:
    torch.set_num_threads(1)
    if model_path is None:
        policy = next(v.policy for v in rule_variants(config["aging_alpha"]) if v.algorithm == algorithm)
    else:
        if digest(model_path) != checksum:
            raise ValueError(f"Checkpoint changed: {model_path}")
        policy = PPOPolicy.load(model_path)
    specs = tuple(NodeSpec(**row) for row in nodes)
    variant = algorithm if seed is None else f"{algorithm}-seed{seed}"
    rows = []
    with torch.inference_mode():
        for record in read_split(test_dir):
            env = make_env(specs, record.tasks, config, record_events=False)
            if isinstance(policy, PPOPolicy):
                policy.check_spaces(env)
            try:
                metrics = run_episode(env, policy, record_actions=True).metrics
            finally:
                env.close()
            rows.append({
                "cpu": cpu, "algorithm": algorithm, "variant": variant, "training_seed": seed,
                "model_sha256": checksum, "training_seconds": None, "load": record.load,
                "sequence_id": record.sequence_id, "sequence_sha256": record.sha256,
                **{name: value for name, value in metrics.items() if not isinstance(value, dict)},
            })
    return rows


def contrasts(capacities: list[int]):
    base = capacities[0]
    for cpu in capacities:
        for ppo in (*PPO, *TRANSFER):
            for rule in RULES:
                yield "vs_rule", ((cpu, ppo),), ((cpu, rule),)
        yield "width", ((cpu, PPO[1]),), ((cpu, PPO[0]),)
        yield "width_transfer", ((cpu, TRANSFER[1]),), ((cpu, TRANSFER[0]),)
        for ppo, transfer in zip(PPO, TRANSFER, strict=True):
            yield "adaptation", ((cpu, ppo),), ((cpu, transfer),)
        if cpu == base:
            continue
        for reference in capacities[:capacities.index(cpu)]:
            for alg in (*RULES, *PPO, *TRANSFER):
                yield "capacity", ((cpu, alg),), ((reference, alg),)
        yield "cpu_width_interaction", ((cpu, PPO[1]), (base, PPO[0])), ((cpu, PPO[0]), (base, PPO[1]))
        for ppo in PPO:
            yield "cpu_vs_sjf_interaction", ((cpu, ppo), (base, "SJF")), ((cpu, "SJF"), (base, ppo))


def paired_results(frame: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    old_to_new = sorted(frame["cpu"].unique())
    rng = np.random.default_rng(protocol["bootstrap"]["seed"])
    resamples = protocol["bootstrap"]["resamples"]
    results = []
    for load in ("overall", *LOADS):
        subset = frame if load == "overall" else frame[frame["load"] == load]
        grouped = subset.groupby(["sequence_id", "cpu", "algorithm"], sort=True)[list(METRICS)].mean()
        cells = grouped.unstack(["cpu", "algorithm"])
        labels = subset.drop_duplicates("sequence_id").set_index("sequence_id").loc[cells.index, "load"].to_numpy()
        strata = [np.flatnonzero(labels == label) for label in sorted(set(labels))]
        draw = np.concatenate([rng.choice(indices, size=(resamples, len(indices))) for indices in strata], axis=1)
        truncated = subset.groupby(["cpu", "algorithm"])["truncated"].any()
        for effect, positive, negative in contrasts(old_to_new):
            for metric in METRICS:
                first = sum(cells[(metric, *key)] for key in positive).to_numpy()
                second = sum(cells[(metric, *key)] for key in negative).to_numpy()
                delta = first - second
                valid = np.isfinite(delta).all() and (
                    metric == "completion_rate" or not any(truncated[key] for key in (*positive, *negative))
                )
                row = {
                    "load": load, "effect": effect, "metric": metric,
                    "cpu": positive[0][0], "algorithm": positive[0][1],
                    "reference_cpu": negative[0][0], "reference_algorithm": negative[0][1],
                    "interaction_reference_cpu": positive[1][0] if len(positive) == 2 else None,
                    "pair_count": len(delta) if valid else 0,
                }
                if valid:
                    low, high = np.quantile(delta[draw].mean(axis=1), [.025, .975])
                    row.update(
                        candidate_mean=float(first.mean()) if len(positive) == 1 else None,
                        reference_mean=float(second.mean()) if len(positive) == 1 else None,
                        mean_difference=float(delta.mean()), ci95_low=float(low), ci95_high=float(high),
                        relative_change_pct=100 * delta.mean() / second.mean()
                        if len(positive) == 1 and second.mean() else None,
                        wins=int(np.count_nonzero(delta > 0 if metric == "completion_rate" else delta < 0))
                        if len(positive) == 1 else None,
                        ties=int(np.count_nonzero(delta == 0)) if len(positive) == 1 else None,
                    )
                results.append(row)
    return pd.DataFrame(results)


def save_plot(summary: pd.DataFrame, output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(10.5, 6.7), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle("CPU capacity and scheduling performance", x=.09, ha="left", fontsize=17, weight="bold")
    colors = ("#6b7280", "#007a66", "#ad6219", "#4262a7", "#8d4197")
    axes = fig.subplots(2, 2, sharex=True)
    capacities = sorted(summary["cpu"].unique())
    for row, (load, title) in enumerate((("high", "High load"), ("overall", "All workloads"))):
        for column, (metric, label) in enumerate(zip(FOCUS, ("Mean turnaround", "P95 wait"), strict=True)):
            ax = axes[row, column]
            for alg, color, marker in zip((*RULES, *PPO), colors, ("o", "s", "^", "D", "P"), strict=True):
                data = summary[(summary["load"] == load) & (summary["algorithm"] == alg)].sort_values("cpu")
                ax.plot(data["cpu"], data[metric], color=color, marker=marker, markersize=5,
                        linewidth=1.6, linestyle="--" if alg in RULES else "-", label=alg)
            ax.set_title(f"{title} · {label}", loc="left")
            ax.set_ylabel("Simulation time units")
            ax.set_xticks(capacities)
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.grid(axis="y", alpha=.25)
            ax.spines[["top", "right"]].set_visible(False)
            if row:
                ax.set_xlabel("Simulated CPU cores")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"capacity_curves.{suffix}", dpi=240)


def run(output: Path, workers: int) -> None:
    protocol = read_json(output / "plan.json")
    runs = audit_checkpoints(output, protocol)
    test_dir = heldout_split(output, protocol)
    jobs = []
    training_times = {}
    for cpu, capacity in protocol["capacities"].items():
        nodes = capacity["nodes"]
        tail = (nodes, protocol["experiment"], test_dir)
        for algorithm in RULES:
            jobs.append((int(cpu), algorithm, None, None, None, *tail))
        for r in runs:
            if r["cpu"] != int(cpu):
                continue
            algorithm = f"PPO-{r['width']}"
            jobs.append((int(cpu), algorithm, r["seed"], output / r["model"], r["sha256"], *tail))
            jobs.append((int(cpu), f"{algorithm}-transfer", r["seed"],
                         ROOT / r["source"]["path"], r["source"]["sha256"], *tail))
            training_times[(int(cpu), f"{algorithm}-seed{r['seed']}")] = r["elapsed_seconds"]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(evaluate_cell, *job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            if index % 5 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)} test cells complete", flush=True)
    records = read_split(test_dir)
    expected = Counter((cpu, alg if seed is None else f"{alg}-seed{seed}", record.sequence_id)
                       for cpu, alg, seed, *_ in jobs for record in records)
    if Counter((r["cpu"], r["variant"], r["sequence_id"]) for r in rows) != expected:
        raise RuntimeError("Held-out test pairings are incomplete")
    for row in rows:
        row["training_seconds"] = training_times.get((row["cpu"], row["variant"]))
    frame = pd.DataFrame(rows).sort_values(["cpu", "algorithm", "variant", "sequence_id"])
    summary = pd.concat([summarize(group, record_actions=True).assign(cpu=cpu)
                         for cpu, group in frame.groupby("cpu")], ignore_index=True)
    diagnostic = [*METRICS, "active_wait_ratio", "non_fastest_ratio", "cpu_utilization", "memory_utilization"]
    seed_groups = pd.concat([frame, frame.assign(load="overall")]).groupby(["cpu", "load", "algorithm", "variant"])
    by_seed = seed_groups[diagnostic].mean()
    by_seed["truncated_runs"] = seed_groups["truncated"].sum()
    by_seed.loc[by_seed["truncated_runs"] > 0, [key for key in METRICS if key != "completion_rate"]] = np.nan
    by_seed = by_seed.reset_index()
    report = output / "evaluation"
    report.mkdir()
    for filename, table in (("metrics", frame), ("summary", summary), ("seed_summary", by_seed),
                            ("paired_effects", paired_results(frame, protocol))):
        table.to_csv(report / f"{filename}.csv", index=False, encoding="utf-8-sig")
    save_plot(summary, report)
    write_json(report / "test_manifest.json", {
        "frozen_sha256": digest(output / "frozen.json"),
        "data_manifest_sha256": digest(test_dir / "manifest.json"),
        "test_sequences": len(records), "episodes": len(frame),
        "truncated_episodes": int(frame["truncated"].sum()), "evaluation_source_sha256": digest(Path(__file__)),
    })
    print(summary.loc[summary["load"].isin(("overall", "high")),
                      ["cpu", "load", "algorithm", "truncated_runs", *METRICS]].to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if (args.run_dir / "evaluation").exists():
        parser.error("Evaluation directory already exists")
    run(args.run_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
