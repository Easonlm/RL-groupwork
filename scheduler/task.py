"""静态任务定义与每回合独立的运行状态。"""
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal

Status = Literal["pending", "waiting", "running", "finished"]


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task_id: str
    arrival_time: int
    cpu_required: int
    memory_required: int
    estimated_duration: float
    actual_workload: float
    is_long: bool = False

    def __post_init__(self) -> None:
        if not self.task_id or type(self.arrival_time) is not int or self.arrival_time < 0:
            raise ValueError("任务须有非空编号和非负整数到达时刻")
        if any(type(n) is not int or n <= 0 for n in (self.cpu_required, self.memory_required)):
            raise ValueError("CPU 与内存需求必须为正整数")
        if any(not isfinite(n) or n <= 0 for n in (self.estimated_duration, self.actual_workload)):
            raise ValueError("预计时长与真实工作量必须为有限正数")

    def estimated_runtime(self, speed: float) -> int:
        return max(1, ceil(self.estimated_duration / speed))


@dataclass(slots=True)
class Task:
    spec: TaskSpec
    status: Status = "pending"
    start_time: int | None = None
    finish_time: int | None = None
    assigned_node: int | None = None
    due_time: int | None = None

    def arrive(self, now: int) -> None:
        if self.status != "pending" or now != self.spec.arrival_time:
            raise ValueError("只能在到达时刻接收未到达任务")
        self.status = "waiting"

    def start(self, now: int, node_id: int, speed: float) -> None:
        if self.status != "waiting" or now < self.spec.arrival_time:
            raise ValueError("只有已到达且正在等待的任务可以启动")
        self.start_time, self.assigned_node = now, node_id
        self.due_time = now + max(1, ceil(self.spec.actual_workload / speed))
        self.status = "running"

    def finish(self, now: int) -> None:
        if self.status != "running" or self.due_time != now:
            raise ValueError("只有到达结束时刻的运行中任务可以完成")
        self.finish_time = now
        self.status = "finished"
