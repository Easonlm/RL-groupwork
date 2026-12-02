"""单节点资源容量与并行运行任务。"""
from dataclasses import dataclass, field
from math import isfinite

from scheduler.task import Task, TaskSpec


@dataclass(frozen=True, slots=True)
class NodeSpec:
    node_id: int
    cpu: int
    memory: int
    speed: float

    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id < 0:
            raise ValueError("节点编号必须为非负整数")
        if any(type(n) is not int or n <= 0 for n in (self.cpu, self.memory)):
            raise ValueError("节点资源容量必须为正整数")
        if not isfinite(self.speed) or self.speed <= 0:
            raise ValueError("节点速度必须为有限正数")

    def fits(self, task: TaskSpec) -> bool:
        return task.cpu_required <= self.cpu and task.memory_required <= self.memory


@dataclass(slots=True)
class Node:
    spec: NodeSpec
    running: list[Task] = field(default_factory=list, init=False)
    used_cpu: int = field(default=0, init=False)
    used_memory: int = field(default=0, init=False)

    @property
    def free_cpu(self) -> int:
        return self.spec.cpu - self.used_cpu

    @property
    def free_memory(self) -> int:
        return self.spec.memory - self.used_memory

    def can_allocate(self, task: Task) -> bool:
        return (
            task.status == "waiting"
            and task.spec.cpu_required <= self.free_cpu
            and task.spec.memory_required <= self.free_memory
        )

    def allocate(self, task: Task, now: int) -> None:
        if not self.can_allocate(task):
            raise ValueError("任务不可分配或节点资源不足")
        task.start(now, self.spec.node_id, self.spec.speed)
        self.running.append(task)
        self.used_cpu += task.spec.cpu_required
        self.used_memory += task.spec.memory_required

    def release(self, now: int) -> list[Task]:
        finished = []
        active = []
        for task in self.running:
            if task.due_time == now:
                task.finish(now)
                self.used_cpu -= task.spec.cpu_required
                self.used_memory -= task.spec.memory_required
                finished.append(task)
            else:
                active.append(task)
        self.running = active
        return finished
