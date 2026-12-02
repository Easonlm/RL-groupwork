"""纯 Python 离散时钟、FIFO 等待池与事件记录。"""
from collections.abc import Sequence
from dataclasses import dataclass

from scheduler.node import Node, NodeSpec
from scheduler.task import Task, TaskSpec


@dataclass(frozen=True, slots=True)
class Event:
    time: int
    kind: str
    task_id: str
    node_id: int | None
    queue_length: int


class Cluster:
    def __init__(
        self, nodes: Sequence[NodeSpec], tasks: Sequence[TaskSpec], *, record_events: bool = True
    ) -> None:
        if not nodes or len({n.node_id for n in nodes}) != len(nodes):
            raise ValueError("至少需要一个节点且节点编号不能重复")
        if not tasks or len({t.task_id for t in tasks}) != len(tasks):
            raise ValueError("任务序列不能为空且编号不能重复")
        if any(not any(node.fits(task) for node in nodes) for task in tasks):
            raise ValueError("存在无法放入任何节点的任务")
        self.nodes = [Node(node) for node in nodes]
        # 稳定排序，同一时刻的任务保留输入顺序。
        self.tasks = [Task(spec) for spec in sorted(tasks, key=lambda spec: spec.arrival_time)]
        self.waiting: list[Task] = []
        self.finished: list[Task] = []
        self.events: list[Event] = []
        self.record_events = record_events
        self.current_time = 0
        self.arrival_index = 0
        self.cpu_ticks = 0
        self.memory_ticks = 0
        self.receive_arrived_tasks()

    def _record(self, kind: str, task: Task) -> None:
        if self.record_events:
            self.events.append(Event(self.current_time, kind, task.spec.task_id,
                                     task.assigned_node, len(self.waiting)))

    def receive_arrived_tasks(self) -> None:
        while self.arrival_index < len(self.tasks):
            task = self.tasks[self.arrival_index]
            if task.spec.arrival_time > self.current_time:
                break
            task.arrive(self.current_time)
            self.waiting.append(task)
            self.arrival_index += 1
            self._record("arrive", task)

    @property
    def unfinished_arrived(self) -> int:
        return self.arrival_index - len(self.finished)

    @property
    def complete(self) -> bool:
        return len(self.finished) == len(self.tasks)

    def allocate(self, task_index: int, node_index: int) -> None:
        if not (0 <= task_index < len(self.waiting) and 0 <= node_index < len(self.nodes)):
            raise ValueError("任务或节点索引无效")
        task = self.waiting[task_index]
        self.nodes[node_index].allocate(task, self.current_time)
        self.waiting.pop(task_index)
        self._record("start", task)

    def advance_time(self) -> int:
        """对区间 [t,t+1) 积分，再先完成旧任务、后接收新任务。"""
        cost = self.unfinished_arrived
        self.cpu_ticks += sum(n.used_cpu for n in self.nodes)
        self.memory_ticks += sum(n.used_memory for n in self.nodes)
        self.current_time += 1
        for node in self.nodes:
            for task in node.release(self.current_time):
                self.finished.append(task)
                self._record("finish", task)
        self.receive_arrived_tasks()
        return -cost

    def assert_consistent(self) -> None:
        """核对任务分区及资源账本，用于测试与实验终点。"""
        running = [task for node in self.nodes for task in node.running]
        pending = self.tasks[self.arrival_index:]
        groups = [pending, self.waiting, running, self.finished]
        accounted = [id(task) for group in groups for task in group]
        assert len(accounted) == len(self.tasks)
        assert set(accounted) == {id(task) for task in self.tasks}
        for group, status in zip(groups, ("pending", "waiting", "running", "finished"), strict=True):
            assert all(task.status == status for task in group)
        for node in self.nodes:
            assert 0 <= node.used_cpu <= node.spec.cpu
            assert 0 <= node.used_memory <= node.spec.memory
            assert node.used_cpu == sum(t.spec.cpu_required for t in node.running)
            assert node.used_memory == sum(t.spec.memory_required for t in node.running)
            assert all(t.assigned_node == node.spec.node_id and t.due_time > self.current_time
                       for t in node.running)
