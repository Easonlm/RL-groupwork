import pytest

from scheduler.cluster import Cluster
from scheduler.node import NodeSpec
from scheduler.task import TaskSpec


def test_manual_cluster():
    jobs = [TaskSpec("a", 0, 3, 4, 3, 3), TaskSpec("b", 0, 1, 12, 4, 4),
            TaskSpec("c", 2, 2, 8, 3, 3)]
    cluster = Cluster([NodeSpec(0, 4, 16, 2)], jobs)
    assert cluster.nodes[0].free_cpu == 4
    assert [task.spec.task_id for task in cluster.waiting] == ["a", "b"]
    with pytest.raises(ValueError):
        cluster.tasks[2].arrive(0)
    cluster.allocate(0, 0)
    cluster.allocate(0, 0)
    assert (cluster.current_time, cluster.nodes[0].free_cpu, cluster.nodes[0].free_memory) == (0, 0, 0)
    with pytest.raises(ValueError):
        cluster.nodes[0].allocate(cluster.tasks[0], 0)
    assert cluster.advance_time() == -2
    assert cluster.advance_time() == -2
    assert cluster.nodes[0].free_memory == 16
    assert cluster.waiting == [cluster.tasks[2]]
    cluster.allocate(0, 0)
    assert cluster.advance_time() == -1
    assert cluster.advance_time() == -1
    assert cluster.complete
    assert (cluster.cpu_ticks, cluster.memory_ticks) == (12, 48)
    assert [(e.kind, e.time) for e in cluster.events if e.task_id == "c"] == [
        ("arrive", 2), ("start", 2), ("finish", 4)]
    cluster.assert_consistent()


def test_resource_rejection_is_atomic():
    jobs = [TaskSpec("a", 0, 2, 12, 2, 2), TaskSpec("b", 0, 1, 8, 2, 2),
            TaskSpec("c", 0, 3, 2, 2, 2)]
    cluster = Cluster([NodeSpec(0, 4, 16, 1)], jobs)
    cluster.allocate(0, 0)
    for index in range(2):
        with pytest.raises(ValueError):
            cluster.allocate(index, 0)
    assert len(cluster.waiting) == 2
    cluster.assert_consistent()


def test_duplicate_and_impossible_rejected():
    node = NodeSpec(0, 4, 16, 1)
    job = TaskSpec("a", 0, 1, 2, 2, 2)
    with pytest.raises(ValueError):
        Cluster([node], [job, job])
    with pytest.raises(ValueError):
        Cluster([node], [TaskSpec("b", 0, 5, 2, 2, 2)])
