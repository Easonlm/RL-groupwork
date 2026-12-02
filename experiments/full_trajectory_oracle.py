"""Reproduce the 200-task high-load online and offline comparison."""
import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict
from math import ceil
from pathlib import Path

import numpy as np

from algorithms.sjf import SJF
from experiments.common import make_env, read_json, write_json
from experiments.early_dispatch import PackingAge, QueueLookahead
from experiments.generate_data import digest, read_split
from experiments.high_load_oracle import AgeFastest, ReplaySchedule, SPLITS
from experiments.metrics import run_episode
from scheduler.settings import ROOT, load_config, load_nodes

RULES = ("SJF", "AgeFastest")
EARLY_POLICIES = ("PackingAge", "Lookahead", "LookaheadWait")
METRICS = ("mean_turnaround", "p95_wait", "long_p95_wait", "mean_wait", "completion_rate",
           "active_wait_ratio", "policy_us")
BOOTSTRAP_SEED = 1203


def dump_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(record, label, nodes, config, schedule=None):
    with closing(make_env(nodes, record.tasks, config, record_events=False)) as env:
        alpha = config["aging_alpha"]
        if label == "SJF":
            policy = SJF()
        elif label == "AgeFastest":
            policy = AgeFastest(alpha)
        elif label == "PackingAge":
            policy = PackingAge(alpha, nodes)
        elif label == "Offline":
            policy = ReplaySchedule(env, schedule)
        else:
            policy = QueueLookahead(env, alpha, label == "LookaheadWait")
        episode = run_episode(env, policy, record_actions=True)
    if not episode.metrics["terminated"] or len(record.tasks) != 200:
        raise RuntimeError(f"Expected a complete 200-job episode: {record.sequence_id}/{label}")
    node_index = {node.node_id: i for i, node in enumerate(nodes)}
    plan = [{"task_id": task["task_id"], "node": node_index[task["assigned_node"]],
             "start": task["start_time"], "finish": task["finish_time"]} for task in episode.tasks]
    if label == "Offline":
        if {row["task_id"]: row for row in plan} != {row["task_id"]: row for row in schedule}:
            raise RuntimeError("The offline schedule was not reproduced in the simulator.")
    return {
        "sequence": record.sequence_id, "algorithm": label, "sequence_sha256": record.sha256,
        **{name: episode.metrics[name] for name in METRICS},
        "total_turnaround": -episode.metrics["raw_return"],
    }, plan


def evaluate_record(job):
    record, labels, nodes, config = job
    return [evaluate(record, label, nodes, config) for label in labels]


def run_online(records, labels, nodes, config, workers):
    jobs = [(record, labels, nodes, config) for record in records]
    if workers == 1:
        return list(map(evaluate_record, jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(evaluate_record, jobs))


def heldout_records(data, previous):
    records = {record.sequence_id: record for split in SPLITS for record in read_split(data / split)
               if record.load == "high"}
    with previous.open(encoding="utf-8-sig", newline="") as file:
        selected = list(csv.DictReader(file))
    result = []
    for row in selected:
        record = records[row["sequence"]]
        if record.sha256 != row["sequence_sha256"]:
            raise ValueError(f"Sequence contents changed: {record.sequence_id}")
        result.append(record)
    if len(result) != len({record.sequence_id for record in result}):
        raise ValueError("Selected high-load sequences are not unique.")
    return result


def online(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    nodes, config = load_nodes(), load_config("experiment")
    dev = [record for record in read_split(args.data_dir / "validation_priority") if record.load == "high"]
    heldout = heldout_records(args.data_dir, args.previous)
    if {r.sha256 for r in dev} & {r.sha256 for r in heldout}:
        raise ValueError("The tuning and test trajectories overlap.")
    labels = (*RULES, *EARLY_POLICIES)
    print(f"Development: {len(dev)} high-load trajectories, {len(labels)} policies", flush=True)
    probe = run_online(dev, labels, nodes, config, args.workers)
    dev_rows = [metrics for result in probe for metrics, _ in result]
    scores = {
        label: {m: float(np.mean([row[m] for row in dev_rows if row["algorithm"] == label]))
                for m in METRICS} for label in labels
    }
    tail_ceiling = 1.05 * min(scores[label]["p95_wait"] for label in RULES)
    admissible = [label for label in EARLY_POLICIES if scores[label]["p95_wait"] <= tail_ceiling]
    selected = min(admissible or EARLY_POLICIES, key=lambda label: (
        scores[label]["mean_turnaround"], scores[label]["p95_wait"]))
    args.output.mkdir(parents=True)
    dump_csv(args.output / "development.csv", dev_rows)
    write_json(args.output / "selection.json", {
        "selected": selected, "admissible": admissible, "development_p95_ceiling": tail_ceiling,
        "development": scores, "development_manifest_sha256": digest(args.data_dir / "validation_priority" / "manifest.json"),
    })
    print(f"Frozen online policy: {selected}; scoring {len(heldout)} full held-out trajectories", flush=True)
    cases = run_online(heldout, (*RULES, selected), nodes, config, args.workers)
    online_rows = [metrics for result in cases for metrics, _ in result]
    dump_csv(args.output / "online.csv", online_rows)
    write_json(args.output / "online_schedules.json", {record.sequence_id: {
        row["algorithm"]: plan for row, plan in result
    } for record, result in zip(heldout, cases, strict=True)})
    write_json(args.output / "online_protocol.json", {
        "previous": str(args.previous.resolve()), "previous_sha256": digest(args.previous),
        "splits": {split: digest(args.data_dir / split / "manifest.json") for split in SPLITS},
        "experiment": config, "nodes": [asdict(node) for node in nodes],
        "sources": {name: digest(ROOT / name) for name in (
            "experiments/full_trajectory_oracle.py", "experiments/early_dispatch.py",
            "experiments/high_load_oracle.py", "scheduler/environment.py", "scheduler/cluster.py",
            "scheduler/observation.py", "algorithms/base.py", "algorithms/sjf.py", "experiments/metrics.py",
        )},
    })
    print(json.dumps({label: {metric: float(np.mean(
        [row[metric] for row in online_rows if row["algorithm"] == label]))
        for metric in ("mean_turnaround", "p95_wait", "long_p95_wait")}
        for label in (*RULES, selected)}, indent=2), flush=True)


def offline(args):
    nodes, config = load_nodes(), load_config("experiment")
    protocol = read_json(args.output / "online_protocol.json")
    previous = Path(protocol["previous"])
    if (digest(previous) != protocol["previous_sha256"] or protocol["experiment"] != config
            or protocol["nodes"] != [asdict(node) for node in nodes] or any(
                digest(args.data_dir / split / "manifest.json") != checksum
                for split, checksum in protocol["splits"].items())):
        raise ValueError("The online experiment configuration or data has changed.")
    records = heldout_records(args.data_dir, previous)
    online_schedules = read_json(args.output / "online_schedules.json")
    suffix = "_refined" if args.refine_from else ""
    refinement = {} if args.refine_from is None else {
        row["sequence"]: row for line in args.refine_from.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))
    }
    request = {
        "workers": args.workers, "steps": args.steps, "lp_seconds": args.lp_seconds,
        "jobs": [{
            "sequence": record.sequence_id, "heuristic_seed": int(record.sha256[:16], 16),
            "nodes": [asdict(node) for node in nodes], "candidate_limit": config["candidate_limit"],
            "tasks": [{
                "task_id": task.task_id, "arrival": task.arrival_time, "cpu": task.cpu_required,
                "memory": task.memory_required, "durations": [
                    max(1, ceil(task.actual_workload / node.speed)) if node.fits(task) else None for node in nodes],
            } for task in record.tasks], "schedules": online_schedules[record.sequence_id],
        } for record in records],
    }
    if refinement:
        if set(refinement) != {record.sequence_id for record in records}:
            raise ValueError("The refinement file does not cover the same trajectories.")
        for job in request["jobs"]:
            previous_result = refinement[job["sequence"]]
            job["schedules"]["PreviousOffline"] = previous_result["schedule"]
            job.update(refine=True, previous_lower=previous_result["lower"],
                       previous_lp_status=previous_result["lp_status"])
    result_path = args.output / f"offline_worker{suffix}.jsonl"
    if result_path.exists():
        raise FileExistsError(result_path)
    with result_path.open("x", encoding="utf-8") as file:
        subprocess.run(
            [args.solver_python, "-u", "-m", "experiments.full_trajectory_solver"], cwd=ROOT, text=True,
            encoding="utf-8", input=json.dumps(request), stdout=file, check=True,
        )
    solved = {result["sequence"]: result for line in result_path.read_text(encoding="utf-8").splitlines()
              if (result := json.loads(line))}
    offline_rows = []
    for record in records:
        result = solved[record.sequence_id]
        metrics, _ = evaluate(record, "Offline", nodes, config, result["schedule"])
        if metrics["total_turnaround"] != result["upper"] or result["lower"] > result["upper"]:
            raise ValueError(f"Offline solver and simulator disagree on {record.sequence_id}.")
        offline_rows.append({**metrics, **{key: result[key] for key in (
            "lower", "upper", "individual_lower", "lp_status", "solver_seconds", "search_seconds")}})
    dump_csv(args.output / f"offline{suffix}.csv", offline_rows)
    write_json(args.output / f"offline_protocol{suffix}.json", {
        "offline_optimizes": "sum of turnaround; its P95 is descriptive",
        "feasible_schedule": "full trace clairvoyant search, enforces original 20-slot queue",
        "lower_bound": "time-indexed LP with resource constraints, fractional starts and relaxed queue visibility",
        "steps": args.steps, "lp_seconds": args.lp_seconds, "workers": args.workers,
        "refinement_source_sha256": digest(args.refine_from) if args.refine_from else None,
        "solver_python": args.solver_python, "scipy_version": next(iter(solved.values()))["scipy_version"],
        "solver_source_sha256": digest(ROOT / "experiments/full_trajectory_solver.py"),
    })
    report(args.output, offline_rows, suffix)


def report(output, offline_rows, suffix=""):
    with (output / "online.csv").open(encoding="utf-8-sig", newline="") as file:
        online = list(csv.DictReader(file))
    selected = read_json(output / "selection.json")["selected"]
    labels = (*RULES, selected, "Offline")
    by_label = {label: {} for label in labels}
    for row in [*online, *offline_rows]:
        by_label[row["algorithm"]][row["sequence"]] = row
    ids = list(by_label["Offline"])
    n = len(ids)
    data = {label: {metric: np.array([float(by_label[label][key][metric]) for key in ids])
                    for metric in (*METRICS, "total_turnaround")} for label in labels}
    blocks = [np.flatnonzero([key.startswith(split + "-") for key in ids]) for split in SPLITS]
    random = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.concatenate([random.choice(block, (10000, len(block))) for block in blocks], axis=1)
    lo = np.array([by_label["Offline"][key]["lower"] for key in ids])
    hi = np.array([by_label["Offline"][key]["upper"] for key in ids])
    best_online = min((*RULES, selected), key=lambda label: data[label]["mean_turnaround"].mean())
    comparisons = {}
    for label in dict.fromkeys((*RULES, best_online)):
        base = data[label]["total_turnaround"]
        metrics = {}
        for metric in ("mean_turnaround", "p95_wait", "long_p95_wait"):
            first = data[label][metric]
            diff = data[selected][metric] - first
            metrics[metric] = {
                "difference": float(diff.mean()), "change_pct": float(100 * diff.mean() / first.mean()),
                "paired_95_ci": np.quantile(diff[samples].mean(axis=1), [.025, .975]).tolist(),
                "wins": int((diff < 0).sum()),
            }
        comparisons[label] = {
            "offline_improvement_pct": [float(100 * (1 - hi.sum() / base.sum())),
                                        float(100 * (1 - lo.sum() / base.sum()))],
            "instances_support_10_pct": int((10 * hi <= 9 * base).sum()),
            "instances_rule_out_10_pct": int((10 * lo > 9 * base).sum()),
            "early_online_vs_baseline": metrics,
        }
    result = {
        "sequences": n, "jobs": 200 * n, "selected_online_policy": selected, "best_online": best_online,
        "offline_mean_turnaround_bounds": [float(lo.mean() / 200), float(hi.mean() / 200)],
        "point_estimates": {label: {metric: float(array.mean()) for metric, array in data[label].items()
                                    if metric != "total_turnaround"} for label in labels},
        "comparisons": comparisons,
    }
    write_json(output / f"summary{suffix}.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for phase in ("online", "offline"):
        sub = phases.add_parser(phase)
        sub.add_argument("--data-dir", type=Path, default=ROOT / "data")
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--workers", type=int, default=4)
        if phase == "online":
            sub.add_argument("--previous", type=Path,
                             default=ROOT / "results/high_load_oracle_bounded/instances.csv")
        else:
            sub.add_argument("--solver-python", default=sys.executable)
            sub.add_argument("--steps", type=int, default=3200)
            sub.add_argument("--lp-seconds", type=float, default=20)
            sub.add_argument("--refine-from", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.phase == "offline" and (args.steps < 0 or args.lp_seconds < 0 or
                                     (not args.lp_seconds and not args.refine_from)):
        parser.error("Use nonnegative solver budgets and provide prior bounds when skipping the LP.")
    (online if args.phase == "online" else offline)(args)


if __name__ == "__main__":
    main()
