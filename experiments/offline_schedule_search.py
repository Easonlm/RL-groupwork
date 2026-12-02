"""Find a strong feasible incumbent for the time-indexed scheduling MILP."""
from math import exp

import numpy as np


def improve_incumbent(job, steps):
    tasks, nodes, anchor = job["tasks"], job["nodes"], job["anchor"]
    locked = job["running"]
    incumbent = job["incumbent_schedule"]
    if not steps:
        return job["incumbent_cost"], incumbent
    by_id = {row["task_id"]: row for row in incumbent}
    starts = [max(task["arrival"], anchor) - anchor for task in tasks]
    duration = [min(p for p in task["durations"] if p) for task in tasks]
    horizon = max(max(starts), max((row["finish"] - anchor for row in locked), default=0)) + sum(duration)
    horizon = max(horizon, max(row["finish"] - anchor for row in incumbent))
    available = np.broadcast_to(np.array([(node["cpu"], node["memory"]) for node in nodes])[:, :, None],
                                (len(nodes), 2, horizon)).copy()
    demands = [np.array([task["cpu"], task["memory"]])[:, None] for task in tasks]
    for row in locked:
        available[row["node"], :, :row["finish"] - anchor] -= np.array([[row["cpu"]], [row["memory"]]])
    placement = [(by_id[task["task_id"]]["node"], by_id[task["task_id"]]["start"] - anchor,
                  by_id[task["task_id"]]["finish"] - anchor) for task in tasks]
    cost_shift = len(tasks) * anchor - sum(task["arrival"] for task in tasks)

    def finish_sum(schedule):
        return sum(finish for _, _, finish in schedule)

    def update_resources(free, i, location, sign):
        node, start, finish = location
        free[node, :, start:finish] += sign * demands[i]

    def place(free, i, preference=None):
        release = starts[i]
        choices = []
        for node, p in enumerate(tasks[i]["durations"]):
            if p is None or release + p > horizon:
                continue
            blocked = np.any(free[node, :, release:] < demands[i], axis=0)
            cuts = np.r_[0, np.cumsum(blocked)]
            feasible = np.flatnonzero(cuts[p:] == cuts[:-p])
            if feasible.size:
                start = release + int(feasible[0])
                finish = start + p
                bias = preference[node] if preference is not None else 0
                choices.append((finish + bias, finish, start, node))
        if not choices:
            return None
        _, finish, start, node = min(choices)
        loc = (node, start, finish)
        update_resources(free, i, loc, -1)
        return loc

    random = np.random.default_rng(job["heuristic_seed"])
    best = current = placement
    best_score = score = finish_sum(current)
    n = len(tasks)
    demand = np.array([task["cpu"] / 32 + task["memory"] / 64 for task in tasks])
    for iteration in range(steps):
        candidate = current.copy()
        if iteration % 40 == 0:
            free = available.copy()
            ranks = (np.array(duration) * random.uniform(0.3, 1.8)
                     + np.array(starts) * random.uniform(0.0, 1.5)
                     + demand * random.uniform(-18.0, 18.0) + random.normal(0, 8, n))
            for i in np.argsort(ranks):
                bias = random.uniform(0, 6, len(nodes))
                loc = place(free, i, bias)
                if loc is None:
                    break
                candidate[i] = loc
            else:
                current, score = candidate, finish_sum(candidate)
                if score < best_score:
                    best, best_score = current, score
            continue
        if iteration % 40 == 20:
            current, score = best, best_score
            candidate = current.copy()
        count = int(random.integers(1, min(n, 6) + 1))
        order = random.choice(n, count, replace=False)
        removed = set(order)
        free = available.copy()
        for i, loc in enumerate(current):
            if i not in removed:
                update_resources(free, i, loc, -1)
        for i in order:
            loc = place(free, i)
            if loc is None:
                break
            candidate[i] = loc
        else:
            proposed = finish_sum(candidate)
            temperature = 1.5 if iteration % 40 < 20 else 0.4
            if proposed <= score or random.random() < exp((score - proposed) / temperature):
                current, score = candidate, proposed
            if proposed < best_score:
                best, best_score = candidate, proposed

    schedule = [
        {"task_id": task["task_id"], "node": node, "start": start + anchor, "finish": finish + anchor}
        for task, (node, start, finish) in zip(tasks, best, strict=True)
    ]
    return best_score + cost_shift, schedule
