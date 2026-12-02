"""Compare online dispatch rules and an offline optimum on warm high-load slices."""
import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import groupby
from math import ceil
from pathlib import Path

import numpy as np

from algorithms.aging import Aging
from algorithms.base import choose
from algorithms.sjf import SJF
from experiments.common import make_env, write_json
from experiments.generate_data import digest, read_split
from experiments.metrics import run_episode
from scheduler.settings import ROOT, load_config, load_nodes
from scheduler.task import TaskSpec

SPLITS = ("ppo81_hybrid_test", "ppo81_masked_test", "ppo81_train384_test", "ppo81_wide_test")
POLICIES = ("SJF", "Aging", "AgeFastest", "Backfill")
MIN_TASKS = 14
PREFERRED_TASKS = 16
MAX_TASKS = 18


@dataclass(frozen=True)
class Window:
    split: str
    sequence: str
    sha256: str
    anchor: int
    tasks: tuple[TaskSpec, ...]
    target: tuple[TaskSpec, ...]
    running: list[dict]


class AgeFastest:
    def __init__(self, alpha):
        self.alpha = alpha

    def select_action(self, observation, mask, view):
        return choose(view, mask, lambda task: task.estimate - self.alpha * task.waiting)


class Backfill:
    """Reserve the earliest estimated start for the FIFO head."""

    def __init__(self, env):
        self.env = env
        self.filled = 0
        self.reserved_waits = 0

    def select_action(self, observation, mask, view):
        width = len(view.nodes)
        if not view.candidates:
            return self.env.wait_action
        head = view.candidates[0]
        feasible = [node for node in range(width) if mask[node]]
        if feasible:
            return min(feasible, key=lambda node: ceil(head.estimate / view.nodes[node].speed))

        # The public view exposes only the first and last resource-release times.
        # Backfill also uses each running job's observed start, request and estimate.
        now = self.env.current_time
        reservations = []
        for i, (spec, runtime, public) in enumerate(zip(
                self.env.node_specs, self.env._cluster.nodes, view.nodes, strict=True)):
            if head.cpu > spec.cpu or head.memory > spec.memory:
                continue
            free_cpu, free_memory = public.free_cpu, public.free_memory
            releases = sorted(
                (max(1, task.spec.estimated_runtime(spec.speed) - (now - task.start_time)),
                 task.spec.cpu_required, task.spec.memory_required)
                for task in runtime.running
            )
            for delay, simultaneous in groupby(releases, key=lambda release: release[0]):
                for _, cpu, memory in simultaneous:
                    free_cpu += cpu
                    free_memory += memory
                if free_cpu >= head.cpu and free_memory >= head.memory:
                    duration = ceil(head.estimate / spec.speed)
                    reservations.append((delay, delay + duration, i, free_cpu, free_memory))
                    break
        delay, _, reserve, free_cpu, free_memory = min(reservations)
        for i, task in enumerate(view.candidates[1:], start=1):
            eligible = []
            for node, spec in enumerate(view.nodes):
                if not mask[i * width + node]:
                    continue
                duration = ceil(task.estimate / spec.speed)
                if (node != reserve or duration <= delay
                        or (task.cpu + head.cpu <= free_cpu and task.memory + head.memory <= free_memory)):
                    eligible.append((duration, node))
            if eligible:
                self.filled += 1
                return i * width + min(eligible)[1]
        self.reserved_waits += int(mask[:-1].any())
        return self.env.wait_action


class AfterAnchor:
    def __init__(self, env, anchor, policy):
        self.env = env
        self.anchor = anchor
        self.policy = policy
        self.prefix = SJF()

    def select_action(self, observation, mask, view):
        policy = self.prefix if self.env.current_time < self.anchor else self.policy
        return policy.select_action(observation, mask, view)


class ReplaySchedule:
    def __init__(self, env, schedule):
        self.env = env
        self.starts = defaultdict(dict)
        for task in schedule:
            self.starts[task["start"]][task["task_id"]] = task["node"]

    def select_action(self, observation, mask, view):
        starts = self.starts.get(self.env.current_time)
        if not starts:
            return self.env.wait_action
        width = len(view.nodes)
        for i, task in enumerate(self.env._cluster.waiting[:self.env.candidate_limit]):
            if task.spec.task_id in starts:
                return i * width + starts.pop(task.spec.task_id)
        raise RuntimeError("The offline schedule attempts to start a task outside the queue.")


def build_window(split, record, nodes, config, random):
    """Keep the original SJF state and entire arrival batches through the cutoff."""
    times = list(dict.fromkeys(task.arrival_time for task in record.tasks[60:141]))
    snapshots = []
    with closing(make_env(nodes, record.tasks, config, record_events=False)) as env:
        observation, _ = env.reset()
        sjf = SJF()
        for anchor in times:
            while env.current_time < anchor:
                action = sjf.select_action(observation, env.action_masks(), env.get_public_view())
                observation, *_ = env.step(action)
            waiting = [task.spec for task in env._cluster.waiting]
            if len(waiting) >= PREFERRED_TASKS:
                continue
            arrivals = (task for task in record.tasks if task.arrival_time > anchor)
            selected = []
            for _, simultaneous in groupby(arrivals, key=lambda task: task.arrival_time):
                batch = list(simultaneous)
                if len(waiting) + len(selected) + len(batch) > MAX_TASKS:
                    break
                selected.extend(batch)
                if len(waiting) + len(selected) >= PREFERRED_TASKS:
                    break
            if len(waiting) + len(selected) < MIN_TASKS or not selected:
                continue
            history = tuple(task for task in record.tasks if task.arrival_time <= anchor)
            running = [
                {"task_id": task.spec.task_id, "node": i, "start": task.start_time, "finish": task.due_time,
                 "cpu": task.spec.cpu_required, "memory": task.spec.memory_required}
                for i, node in enumerate(env._cluster.nodes) for task in node.running
            ]
            snapshots.append(Window(split, record.sequence_id, record.sha256, anchor, history + tuple(selected),
                                    tuple(waiting + selected), running))
    if not snapshots:
        raise RuntimeError(f"No valid high-load window in {record.sequence_id}")
    return snapshots[int(random.integers(len(snapshots)))]


def run_window(window, nodes, config, label, schedule=None):
    with closing(make_env(nodes, window.tasks, config, record_events=False)) as env:
        alpha = config["aging_alpha"]
        if label == "Offline":
            policy = ReplaySchedule(env, schedule)
        elif label == "Backfill":
            policy = Backfill(env)
        else:
            policy = {"SJF": SJF(), "Aging": Aging(alpha), "AgeFastest": AgeFastest(alpha)}[label]
        episode = run_episode(env, AfterAnchor(env, window.anchor, policy))
    if not episode.metrics["terminated"]:
        raise RuntimeError(f"Incomplete replay for {window.sequence}, {label}")
    task_ids = {task.task_id for task in window.target}
    node_index = {node.node_id: i for i, node in enumerate(nodes)}
    by_id = {task["task_id"]: task for task in episode.tasks}
    for task in window.running:
        row = by_id[task["task_id"]]
        if (row["start_time"], row["finish_time"], node_index[row["assigned_node"]]) != (
                task["start"], task["finish"], task["node"]):
            raise RuntimeError("The replay changed the shared warm starting state.")
    rows = [task for task in episode.tasks if task["task_id"] in task_ids]
    if len(rows) != len(task_ids) or any(row["start_time"] < window.anchor for row in rows):
        raise RuntimeError("The measured tasks must all be dispatched from the anchor onward.")
    result = {
        "cost": sum(task["turnaround_time"] for task in rows),
        "schedule": [
            {"task_id": task["task_id"], "node": node_index[task["assigned_node"]],
             "start": task["start_time"], "finish": task["finish_time"]} for task in rows
        ],
    }
    if label == "Backfill":
        result.update(filled=policy.filled, reserved_waits=policy.reserved_waits)
    if label == "Offline":
        key = lambda row: row["task_id"]
        if sorted(result["schedule"], key=key) != sorted(schedule, key=key):
            raise RuntimeError("The offline assignment was not reproduced in the simulator.")
    return result


def solver_job(window, nodes, baseline, time_limit, heuristic_steps):
    return {
        "anchor": window.anchor, "nodes": [asdict(node) for node in nodes], "running": window.running,
        "incumbent_cost": baseline["cost"], "incumbent_schedule": baseline["schedule"],
        "time_limit": time_limit, "heuristic_steps": heuristic_steps,
        "heuristic_seed": int(window.sha256[:16], 16),
        "tasks": [
            {"task_id": task.task_id, "arrival": task.arrival_time, "cpu": task.cpu_required,
             "memory": task.memory_required, "durations": [
                 max(1, ceil(task.actual_workload / node.speed)) if node.fits(task) else None
                 for node in nodes
             ]}
            for task in window.target
        ],
    }


def summarize(rows, seed):
    random = np.random.default_rng(seed)
    blocks = [np.flatnonzero([row["split"] == split for row in rows]) for split in SPLITS]
    samples = np.concatenate([random.choice(block, (10000, len(block))) for block in blocks], axis=1)
    task_count = sum(row["tasks"] for row in rows)
    lo = np.array([row["offline_lower"] for row in rows])
    hi = np.array([row["offline_upper"] for row in rows])
    comparisons = {}
    for label in (*POLICIES, "BestPerInstance"):
        base = np.array([row[label] for row in rows])
        at_least = 100 * (1 - hi.sum() / base.sum())
        at_most = 100 * (1 - lo.sum() / base.sum())
        comparisons[label] = {
            "mean_turnaround": float(base.sum() / task_count),
            "improvement_min_pct": float(at_least), "improvement_max_pct": float(at_most),
            "bootstrap_95_envelope_pct": [
                float(np.quantile(100 * (1 - hi[samples].sum(axis=1) / base[samples].sum(axis=1)), .025)),
                float(np.quantile(100 * (1 - lo[samples].sum(axis=1) / base[samples].sum(axis=1)), .975)),
            ],
            "instances_support_10_pct": int((10 * hi <= 9 * base).sum()),
            "instances_rule_out_10_pct": int((10 * lo > 9 * base).sum()),
        }
    best = min(POLICIES, key=lambda name: comparisons[name]["mean_turnaround"])
    return {
        "instances": len(rows), "tasks": task_count, "exact_instances": int((lo == hi).sum()),
        "offline_mean_turnaround_lower": float(lo.sum() / task_count),
        "offline_mean_turnaround_upper": float(hi.sum() / task_count),
        "best_fixed_rule": best, "comparisons": comparisons,
        "backfilled_tasks": sum(row["backfilled_tasks"] for row in rows),
        "backfill_reservation_waits": sum(row["backfill_reservation_waits"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-split", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--solver-python", default=sys.executable)
    parser.add_argument("--time-limit", type=float, default=8)
    parser.add_argument("--heuristic-steps", type=int, default=900)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.per_split <= 20 or args.workers < 1 or args.time_limit <= 0 or args.heuristic_steps < 0:
        parser.error("Use 1–20 sequences per split, positive worker and time limits, and nonnegative search steps.")
    if args.output.exists():
        raise FileExistsError(args.output)
    random = np.random.default_rng(args.seed)
    nodes, config = load_nodes(), load_config("experiment")
    windows, baselines, jobs = [], [], []
    for split in SPLITS:
        population = [record for record in read_split(args.data_dir / split) if record.load == "high"]
        for record_id in sorted(random.choice(len(population), args.per_split, replace=False)):
            window = build_window(split, population[record_id], nodes, config, random)
            online = {label: run_window(window, nodes, config, label) for label in POLICIES}
            best = min(online.values(), key=lambda result: result["cost"])
            windows.append(window)
            baselines.append(online)
            jobs.append(solver_job(window, nodes, best, args.time_limit, args.heuristic_steps))
        print(f"Prepared {split}: {args.per_split} high-load windows", flush=True)

    process = subprocess.run(
        [args.solver_python, "-m", "experiments.offline_milp"], cwd=ROOT, text=True, encoding="utf-8",
        input=json.dumps({"jobs": jobs, "workers": args.workers}), stdout=subprocess.PIPE, check=True,
    )
    solved = json.loads(process.stdout)
    rows, schedules = [], []
    for window, online, optimum in zip(windows, baselines, solved, strict=True):
        replay = run_window(window, nodes, config, "Offline", optimum["schedule"])
        if replay["cost"] != optimum["upper"]:
            raise RuntimeError("The MILP objective and simulator disagree.")
        costs = {label: online[label]["cost"] for label in POLICIES}
        rows.append({
            "split": window.split, "sequence": window.sequence, "sequence_sha256": window.sha256,
            "anchor": window.anchor, "last_target_arrival": max(task.arrival_time for task in window.target),
            "tasks": len(window.target), "queued_at_anchor": sum(
                task.arrival_time <= window.anchor for task in window.target),
            "running_at_anchor": len(window.running), **costs, "BestPerInstance": min(costs.values()),
            "offline_lower": optimum["lower"], "offline_upper": optimum["upper"],
            "heuristic_upper": optimum["heuristic_upper"], "lp_lower": optimum["lp_lower"],
            "status": optimum["status"], "solver_seconds": round(optimum["seconds"], 4),
            "solver_columns": optimum["columns"], "backfilled_tasks": online["Backfill"]["filled"],
            "backfill_reservation_waits": online["Backfill"]["reserved_waits"],
        })
        schedules.append({
            "sequence": window.sequence, "running": window.running,
            "target_task_ids": [task.task_id for task in window.target],
            **{name: result["schedule"] for name, result in online.items()},
            "Offline": optimum["schedule"],
        })
    summary = summarize(rows, args.seed + 1)
    args.output.mkdir(parents=True)
    with (args.output / "instances.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "schedules.json", schedules)
    write_json(args.output / "experiment.json", {
        "sampling_seed": args.seed, "per_split": args.per_split, "anchor_indices_in_source": [60, 140],
        "target_size_range": [MIN_TASKS, MAX_TASKS], "prefix": "SJF",
        "solver": "scipy.optimize.milp / HiGHS", "scipy_version": solved[0]["scipy_version"],
        "lower_bound": "Time-indexed LP and MILP relaxation with optional late starts that consume no capacity",
        "heuristic_steps_per_instance": args.heuristic_steps,
        "time_limit_seconds_per_instance": args.time_limit, "workers": args.workers,
        "solver_python": args.solver_python, "experiment": config, "nodes": [asdict(node) for node in nodes],
        "data_manifest_sha256": {split: digest(args.data_dir / split / "manifest.json") for split in SPLITS},
        "implementation_sha256": {name: digest(ROOT / name) for name in (
            "experiments/high_load_oracle.py", "experiments/offline_milp.py",
            "experiments/offline_schedule_search.py", "experiments/offline_schedule_bounds.py",
            "scheduler/environment.py",
            "scheduler/cluster.py", "scheduler/node.py", "scheduler/task.py", "experiments/metrics.py",
            "algorithms/base.py", "algorithms/sjf.py", "algorithms/aging.py",
        )},
    })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
