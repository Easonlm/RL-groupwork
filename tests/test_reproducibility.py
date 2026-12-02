from scheduler.generator import calibrated_capacity, generate_tasks, load_tasks, save_tasks
from scheduler.settings import LOADS, load_config, load_nodes


def test_reproducible_csv(tmp_path):
    nodes = load_nodes()
    workload = load_config("experiment")["workload"]
    for load in LOADS:
        tasks = generate_tasks(nodes, workload, load, 42, task_count=20)
        assert tasks == generate_tasks(nodes, workload, load, 42, task_count=20)
        assert tasks != generate_tasks(nodes, workload, load, 43, task_count=20)
        assert all(any(node.fits(task) for node in nodes) for task in tasks)
        assert [task.arrival_time for task in tasks] == sorted(task.arrival_time for task in tasks)
        path = tmp_path / f"{load}.csv"
        save_tasks(path, tasks)
        assert load_tasks(path) == tasks
    assert 0.6 < calibrated_capacity(nodes, workload) < 0.7
