"""训练期间的固定序列、确定性选模。"""
import csv
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from algorithms.base import Policy
from experiments.generate_data import SequenceRecord
from scheduler.environment import ClusterEnv


class Validation:
    def __init__(self, env: ClusterEnv, records: Sequence[SequenceRecord], path: Path) -> None:
        self.env = env
        self.records = records
        self.path = path
        self.last_step = self.best_step = 0
        self.best_key = (float("inf"), float("inf"))
        self.rows: list[dict[str, Any]] = []

    def evaluate(self, policy: Policy, step: int, save: Callable[[], None]) -> None:
        rows = []
        for record in self.records:
            obs, _ = self.env.reset(options={"tasks": record.tasks})
            while True:
                mask = self.env.action_masks()
                action = policy.select_action(obs, mask, self.env.get_public_view())
                if not self.env.action_space.contains(action) or not mask[action]:
                    raise RuntimeError("验证推理返回了被屏蔽的动作")
                obs, _, terminated, truncated, info = self.env.step(action)
                if terminated or truncated:
                    break
            rows.append({
                "step": step, "sequence_id": record.sequence_id, "load": record.load,
                "raw_return": info["raw_return"], "cost_per_task": -info["raw_return"] / len(record.tasks),
                "unfinished_ratio": info["unfinished_ratio"],
            })
        key = (float(np.mean([row["unfinished_ratio"] for row in rows])),
               float(np.mean([row["cost_per_task"] for row in rows])))
        if key < self.best_key:
            save()
            self.best_key, self.best_step = key, step
        self.last_step = step
        self.write_rows(rows)
        print(f"validation step={step}: unfinished={key[0]:.4f}, cost/task={key[1]:.3f}", flush=True)

    def write_rows(self, rows: list[dict[str, Any]]) -> None:
        self.rows.extend(rows)
        with (self.path / "validation.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
