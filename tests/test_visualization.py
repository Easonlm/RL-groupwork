from streamlit.testing.v1 import AppTest

from scheduler.settings import ROOT
from visualization.plots import gantt


def test_parallel_tasks_have_separate_gantt_rows():
    tasks = [
        {"task_id": label, "start_time": 0, "finish_time": 3, "arrival_time": 0,
         "cpu_required": 2, "memory_required": 4, "assigned_node": 2}
        for label in ("A", "B")
    ]
    figure = gantt(tasks, 4)
    assert list(figure.data[0].y) == ["A", "B"]
    assert list(figure.data[0].base) == [0, 0]


def test_streamlit_run_and_replay():
    app = AppTest.from_file(str(ROOT / "visualization" / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert len([item for item in app.subheader if item.value.startswith("Node ")]) == 4
    app.number_input(key="task-count").set_value(8)
    app.button(key="run").click().run()
    assert not app.exception
    assert app.metric[3].value == "8 / 8"
    end = app.slider(key="replay-time").max
    app.slider(key="replay-time").set_value(int(end)).run()
    assert not app.exception
    assert any("已完成 8" in caption.value for caption in app.caption)
