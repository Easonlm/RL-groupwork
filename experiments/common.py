"""实验使用的环境配置和 JSON 文件工具。"""
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scheduler.environment import ActionMode, ClusterEnv, TaskSource
from scheduler.node import NodeSpec
from scheduler.task import TaskSpec


def make_env(
    nodes: Sequence[NodeSpec], tasks: Sequence[TaskSpec] | TaskSource, config: dict[str, Any],
    *, include_backlog: bool = True, record_events: bool = True,
    action_mode: ActionMode = "joint",
) -> ClusterEnv:
    scales = config["normalization"]
    return ClusterEnv(
        nodes, tasks, candidate_limit=config["candidate_limit"],
        max_time=config["max_time"], reward_scale=config["reward_scale"],
        include_backlog=include_backlog, record_events=record_events,
        action_mode=action_mode,
        duration_scale=scales["duration"], waiting_scale=scales["waiting"], backlog_scale=scales["backlog"],
    )


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)
