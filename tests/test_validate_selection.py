import pandas as pd

from experiments.validate_selection import screen


def _row(width, name, p95, turnaround, unfinished=0):
    return {
        "window": width, "strategy": f"{name}-W{width}", "load": "high", "sequences": 20, "runs": 20,
        "truncated": int(unfinished > 0), "unfinished_ratio": unfinished, "p95_wait": p95,
        "mean_turnaround": turnaround,
    }


def test_screen_uses_best_rule_for_each_metric_within_the_same_window():
    rows = [
        _row(20, "FCFS", 30, 120), _row(20, "SJF", 20, 110), _row(20, "Aging", 22, 100),
        _row(40, "FCFS", 30, 120), _row(40, "SJF", 18, 110), _row(40, "Aging", 22, 100),
        _row(20, "PPO-Top1", 21, 90), _row(20, "PPO-Top2", 21.01, 80),
        _row(20, "PPO-Top4", 19, 70, unfinished=0.01), _row(20, "Balance", 21, 90.01),
        _row(40, "PPO-Top1", 21, 90),
    ]
    result = screen(pd.DataFrame(rows)).set_index("strategy")
    assert result.loc["PPO-Top1-W20", "best_p95_rule"] == "SJF-W20"
    assert result.loc["PPO-Top1-W20", "best_turnaround_rule"] == "Aging-W20"
    assert result.loc["PPO-Top1-W20", "status"] == "qualified"
    assert result.loc["Balance-W20", "status"] == "turnaround"
    assert result.loc["PPO-Top2-W20", "status"] == "p95"
    assert result.loc["PPO-Top1-W40", "status"] == "p95"
    assert result.loc["PPO-Top4-W20", "status"] == "incomplete"
    assert pd.isna(result.loc["PPO-Top2-W20", "passes_turnaround"])
    assert pd.isna(result.loc["PPO-Top4-W20", "passes_turnaround"])
