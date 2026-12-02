"""从项目目录读取 YAML，避免入口工作目录影响配置。"""
from pathlib import Path
from typing import Any

import yaml

from scheduler.node import NodeSpec

ROOT = Path(__file__).resolve().parents[1]
LOADS = ("low", "medium", "high", "burst")


def load_config(name: str) -> dict[str, Any]:
    with (ROOT / "config" / f"{name}.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_nodes() -> tuple[NodeSpec, ...]:
    return tuple(NodeSpec(**row) for row in load_config("nodes")["nodes"])
