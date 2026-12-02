"""Online scheduling policies using estimates from already visible jobs."""
from math import ceil, sqrt

import numpy as np

from algorithms.base import choose


class PackingAge:
    def __init__(self, alpha, nodes):
        cpu = max(node.cpu for node in nodes)
        memory = max(node.memory for node in nodes)
        self.priority = lambda task: (
            task.estimate * sqrt(max(task.cpu / cpu, task.memory / memory)) - alpha * task.waiting
        )

    def select_action(self, observation, mask, view):
        return choose(view, mask, self.priority)


def first_interval(free, demand, length, release):
    length = int(length)
    if release + length > free.shape[-1]:
        return None
    blocked = np.any(free[:, release:] < demand, axis=0)
    prefix = np.r_[0, np.cumsum(blocked)]
    slots = np.flatnonzero(prefix[length:] == prefix[:-length])
    return release + int(slots[0]) if slots.size else None


class QueueLookahead:
    """Compare immediate placements by simulating a short queue with known estimates."""

    def __init__(self, env, alpha, allow_wait=False):
        self.env = env
        self.alpha = alpha
        self.allow_wait = allow_wait

    def select_action(self, observation, mask, view):
        if not mask[:-1].any():
            return self.env.wait_action
        width = len(view.nodes)
        candidates = view.candidates
        ranks = sorted(range(len(candidates)), key=lambda i: candidates[i].estimate
                       - self.alpha * candidates[i].waiting)
        first_feasible = next(i for i in ranks if mask[i * width:(i + 1) * width].any())
        shortlist = ranks[:6]
        if first_feasible not in shortlist:
            shortlist[-1] = first_feasible
        immediate = [i for i in shortlist if mask[i * width:(i + 1) * width].any()][:3]
        options = [(i, n) for i in immediate for n in range(width) if mask[i * width + n]]
        if len(options) == 1 and not self.allow_wait:
            return options[0][0] * width + options[0][1]

        specs = self.env.node_specs
        now = self.env.current_time
        modeled = {}
        horizon = max(node.latest_remaining for node in view.nodes) + 2
        for i in shortlist:
            task = candidates[i]
            durations = tuple(ceil(task.estimate / node.speed)
                              if task.cpu <= node.cpu and task.memory <= node.memory else None
                              for node in specs)
            modeled[i] = (np.array([[task.cpu], [task.memory]]), durations,
                          1.0 + min(task.waiting, 200) / 400)
            horizon += max(duration for duration in durations if duration is not None)
        available = np.broadcast_to(np.array([(node.cpu, node.memory) for node in specs])[:, :, None],
                                    (width, 2, horizon)).copy()
        # Inspect only online-observable requests, estimated durations and start times.
        for n, node in enumerate(self.env._cluster.nodes):
            for task in node.running:
                remaining = max(1, task.spec.estimated_runtime(specs[n].speed) - (now - task.start_time))
                available[n, :, :remaining] -= np.array([[task.spec.cpu_required],
                                                          [task.spec.memory_required]])

        def score(forced=None):
            free = available.copy()
            total = 0.0
            release = 1 if forced is None else 0
            placed = None
            if forced is not None:
                placed, n = forced
                demand, durations, weight = modeled[placed]
                duration = durations[n]
                free[n, :, :duration] -= demand
                total += weight * duration
            for i in shortlist:
                if i == placed:
                    continue
                demand, durations, weight = modeled[i]
                choices = []
                for n, duration in enumerate(durations):
                    if duration is None:
                        continue
                    start = first_interval(free[n], demand, duration, release)
                    if start is not None:
                        choices.append((start + duration, start, n))
                finish, start, n = min(choices)
                free[n, :, start:finish] -= demand
                total += weight * finish
            return total

        best_score, _, _, action = min(
            (score((i, n)), ranks.index(i), modeled[i][1][n], i * width + n) for i, n in options
        )
        near_release = any(0 < node.earliest_remaining <= 3 for node in view.nodes)
        if self.allow_wait and near_release and score() + 0.75 < best_score:
            return self.env.wait_action
        return action
