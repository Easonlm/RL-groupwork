import pandas as pd
import pytest

from algorithms.fcfs import FCFS
from experiments.metrics import compare_rules, run_episode, summarize
from scheduler.environment import ClusterEnv
from scheduler.node import NodeSpec
from scheduler.task import TaskSpec


def test_capacity_time_and_timeline():
    env = ClusterEnv([NodeSpec(7, 4, 8, 1)], [TaskSpec("one", 1, 2, 2, 2, 2)])
    row = run_episode(env, FCFS(), record_timeline=True)
    assert row.metrics["cpu_utilization"] == pytest.approx(1 / 3)
    assert row.metrics["memory_utilization"] == pytest.approx(1 / 6)
    assert row.metrics["mean_turnaround"] == 2 and row.metrics["makespan"] == 3
    assert row.metrics["decision_us"] == pytest.approx(row.metrics["policy_us"] + row.metrics["environment_us"])
    assert [state["time"] for state in row.timeline] == [0, 1, 2, 3]
    assert [state["cpu"] for state in row.timeline] == [0, 0.5, 0.5, 0]
    assert row.timeline[-1]["finished"] == 1


def test_censoring_and_seed_aggregation():
    env = ClusterEnv([NodeSpec(0, 4, 8, 1)], [TaskSpec("one", 0, 2, 2, 2, 2)], max_time=1)
    incomplete = run_episode(env, FCFS()).metrics
    assert incomplete["mean_turnaround"] is None and incomplete["p95_wait"] is None
    assert incomplete["turnaround_lower_bound"] == 1 and incomplete["unfinished_ratio"] == 1
    base = {**incomplete, "load": "low", "training_seconds": None}
    rows = []
    for sequence, fcfs_score, first, second in (("x", 10, 7, 9), ("y", 20, 15, 17)):
        for algorithm, variant, score in (("FCFS", "FCFS", fcfs_score), ("PPO", "seed1", first),
                                           ("PPO", "seed2", second)):
            rows.append({**base, "sequence_id": sequence, "algorithm": algorithm, "variant": variant,
                         "mean_turnaround": score, "p95_wait": score, "truncated": False})
    frame = pd.DataFrame(rows)
    summary = summarize(frame)
    ppo = summary[(summary["load"] == "overall") & (summary["algorithm"] == "PPO")].iloc[0]
    assert ppo["mean_turnaround"] == 12
    assert ppo["mean_turnaround_sequence_std"] == pytest.approx(8 / 2**0.5)
    assert ppo["mean_turnaround_seed_std"] == pytest.approx(2 / 2**0.5)
    comparison = compare_rules(frame, summary)
    turn = comparison[(comparison["load"] == "overall") &
                      (comparison["algorithm"] == "PPO") & (comparison["metric"] == "mean_turnaround")].iloc[0]
    assert turn["paired_difference"] == -3 and turn["relative_change_pct"] == -20
    frame.loc[1, "truncated"] = True
    assert summarize(frame).query("algorithm == 'PPO'")["mean_turnaround"].isna().all()
