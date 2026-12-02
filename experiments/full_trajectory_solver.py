"""Feasible clairvoyant schedules and LP certificates for full trajectories."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from math import ceil, exp
from time import perf_counter

import numpy as np

from experiments.early_dispatch import first_interval


def feasible_search(job, steps):
    tasks, nodes, schedules = job["tasks"], job["nodes"], job["schedules"]
    limit = job["candidate_limit"]
    lookup = {task["task_id"]: i for i, task in enumerate(tasks)}
    arrivals = np.array([task["arrival"] for task in tasks])
    if np.any(np.diff(arrivals) < 0):
        raise ValueError("FIFO feasibility requires ordered task arrivals.")
    durations = [task["durations"] for task in tasks]
    demand = np.array([[task["cpu"], task["memory"]] for task in tasks])[:, :, None]
    capacity = np.array([[node["cpu"], node["memory"]] for node in nodes])[:, :, None]
    shortest = np.array([min(p for p in times if p is not None) for times in durations])
    bulk = np.max(demand[:, :, 0] / capacity[:, :, 0].max(axis=0), axis=1)
    horizon = max(row["finish"] for plan in schedules.values() for row in plan) + 128
    empty = np.broadcast_to(capacity, (len(nodes), 2, horizon)).copy()
    rng = np.random.default_rng(job["heuristic_seed"])
    num = len(tasks)
    earlier = np.tri(num, k=-1, dtype=bool)
    refine = job.get("refine", False)
    cycle = 400 if refine else 160

    def tally(plan):
        return int(plan[:, 2].sum() - arrivals.sum())

    def visible(plan):
        starts = plan[:, 1]
        return not np.any(np.sum(earlier & (starts[None, :] > starts[:, None]), axis=1) >= limit)

    def resources(free, i, placement, sign):
        node, start, finish = placement
        free[node, :, start:finish] += sign * demand[i]

    def as_array(plan):
        placement = np.empty((num, 3), dtype=np.int64)
        for row in plan:
            placement[lookup[row["task_id"]]] = row["node"], row["start"], row["finish"]
        return placement

    def insert(free, plan, i, bias):
        release = arrivals[i]
        if i >= limit:
            # At least i-(limit-1) prior FIFO entries must have been dispatched.
            release = max(release, np.partition(plan[:i, 1], i - limit)[i - limit])
        choices = []
        for node, duration in enumerate(durations[i]):
            if duration is None:
                continue
            start = first_interval(free[node], demand[i], duration, release)
            if start is not None:
                choices.append((start + duration + bias[node], start + duration, start, node))
        if not choices:
            return False
        _, end, start, node = min(choices)
        plan[i] = node, start, end
        resources(free, i, plan[i], -1)
        return True

    seeds = [as_array(plan) for plan in schedules.values()]
    current = best = min(seeds, key=tally)
    score = best_score = tally(current)
    free = empty.copy()
    no_bias = np.zeros(len(nodes))
    for i, row in enumerate(current):
        resources(free, i, row, -1)

    for iteration in range(steps):
        if iteration % cycle == 0:
            candidate = np.zeros((num, 3), dtype=np.int64)
            candidate_free = empty.copy()
            if refine:
                priorities = best[:, 1] + rng.normal(0, rng.uniform(1, 18), num)
                priorities += rng.uniform(-.22, .30) * shortest
            else:
                beta = rng.uniform(.25, 2.8)
                priorities = arrivals + beta * shortest * np.power(bulk, rng.uniform(-.24, .45))
                priorities += rng.normal(0, rng.uniform(0, 6), num)
            bias = rng.uniform(0, rng.uniform(0, 3), len(nodes))
            if all(insert(candidate_free, candidate, i, bias) for i in np.argsort(priorities)) and visible(candidate):
                proposed = tally(candidate)
                if proposed < best_score:
                    best, best_score = candidate, proposed
                if (not refine and iteration % 320 == 0) or proposed <= score:
                    current, score, free = candidate, proposed, candidate_free
            continue
        if iteration % cycle == cycle // 2:
            current, score = best, best_score
            free = empty.copy()
            for i, row in enumerate(current):
                resources(free, i, row, -1)

        center = int(rng.integers(num))
        spread = rng.choice((8, 15, 25, 45, 80) if refine else (15, 30, 60, 110))
        t0 = current[center, 1]
        near = np.flatnonzero((current[:, 1] <= t0 + spread) & (current[:, 2] >= t0 - spread))
        if refine and iteration % 4 == 0:
            local = np.flatnonzero(abs(current[:, 1] - t0) <= spread)
            subset = rng.choice(local, size=min(len(local), int(rng.integers(8, 29))), replace=False)
        else:
            subset = rng.choice(near, size=min(len(near), int(rng.integers(1, 13))), replace=False)
        order = subset.copy()
        if refine and iteration % 4 == 0:
            ranks = (rng.uniform(.8, 1.2) * current[order, 1] + rng.uniform(-.5, .7) * shortest[order]
                     + rng.uniform(-.2, .4) * arrivals[order] + rng.normal(0, 4, len(order)))
            order = order[np.argsort(ranks, kind="stable")]
        elif iteration % 3 == 0:
            order = order[np.argsort(shortest[order] + .25 * arrivals[order], kind="stable")]
        candidate, candidate_free = current.copy(), free.copy()
        candidate[subset, 1] = 0
        for i in subset:
            resources(candidate_free, i, current[i], 1)
        bias = no_bias if iteration % 5 else rng.uniform(0, 7 if refine else 3, len(nodes))
        if not all(insert(candidate_free, candidate, i, bias) for i in order):
            continue
        proposed = score + int(candidate[subset, 2].sum() - current[subset, 2].sum())
        temperature = (3.2 if refine else 1.8) if iteration % cycle < cycle // 2 else .85
        if (proposed <= score or rng.random() < exp((score - proposed) / temperature)) and visible(candidate):
            current, score, free = candidate, proposed, candidate_free
            if score < best_score:
                best, best_score = current, score
    if not visible(best):
        raise RuntimeError("The offline schedule violates the FIFO candidate window.")
    result = [{"task_id": task["task_id"], "node": int(node), "start": int(start), "finish": int(end)}
              for task, (node, start, end) in zip(tasks, best, strict=True)]
    return best_score, result, int(shortest.sum())


def linear_bound(job, incumbent, limit_seconds):
    """Solve and certify a sparse resource-balance relaxation of integral schedules."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_array

    tasks, nodes = job["tasks"], job["nodes"]
    n = len(tasks)
    incumbent_by_id = {row["task_id"]: row for row in incumbent}
    cutoff = [max(task["arrival"] + 48, incumbent_by_id[task["task_id"]]["start"] + 36) for task in tasks]
    horizon = max(cutoff) + max(p for task in tasks for p in task["durations"] if p is not None)
    limit = np.repeat(np.array([[node["cpu"], node["memory"]] for node in nodes]).ravel(), horizon)
    owners, costs = [], []
    rows, cols, values = [], [], []

    def add(row, col, value):
        rows.append(row)
        cols.append(col)
        values.append(value)

    for i, task in enumerate(tasks):
        release = task["arrival"]
        for node, duration in enumerate(task["durations"]):
            if duration is None:
                continue
            for start in range(release, cutoff[i] + 1):
                col = len(costs)
                owners.append(i)
                costs.append(start + duration - release)
                add(i, col, 1)
                for resource, required in enumerate((task["cpu"], task["memory"])):
                    offset = n + (2 * node + resource) * horizon
                    add(offset + start, col, required)
                    if start + duration < horizon:
                        add(offset + start + duration, col, -required)
        # A start after the cutoff pays its earliest possible turnaround and
        # consumes no resources, which can only improve this relaxation.
        owners.append(i)
        add(i, len(costs), 1)
        costs.append(cutoff[i] + 1 - release + min(p for p in task["durations"] if p is not None))

    start_count = len(costs)
    for i in range(len(limit)):
        add(n + i, start_count + i, -1)
        if (i + 1) % horizon:
            add(n + i + 1, start_count + i, 1)
    matrix = coo_array((np.array(values, dtype=float), (np.array(rows, dtype=np.int32),
                       np.array(cols, dtype=np.int32))),
                       shape=(n + len(limit), start_count + len(limit))).tocsc()
    coefficients = np.r_[costs, np.zeros(len(limit))]
    result = linprog(
        coefficients, A_eq=matrix, b_eq=np.r_[np.ones(n), np.zeros(len(limit))],
        bounds=np.c_[np.zeros(len(coefficients)), np.r_[np.full(start_count, np.inf), limit]],
        method="highs-ipm", options={"time_limit": limit_seconds, "presolve": False},
    )
    if not result.success:
        return None, result.status
    # Construct a dual-feasible certificate from the resource equality prices.
    # Every start variable receives the largest compatible task price, including
    # the late-start alternative. Upper-bound prices for occupancy are <= 0.
    resource_prices = result.eqlin.marginals[n:]
    contributions = matrix[n:, :].T @ resource_prices
    individual = np.full(n, np.inf)
    np.minimum.at(individual, owners, coefficients[:start_count] - contributions[:start_count])
    occupancy_prices = np.minimum(0, -contributions[start_count:])
    bound = ceil(individual.sum() + np.dot(occupancy_prices, limit) - 1e-4)
    if bound > result.fun + 1.0001:
        raise RuntimeError("The dual certificate exceeds the primal relaxation.")
    return bound, result.status


def solve(job):
    import scipy

    start = perf_counter()
    upper, schedule, individual = feasible_search(job, job["steps"])
    searched = perf_counter()
    lp, status = (linear_bound(job, schedule, job["lp_seconds"])
                  if job["lp_seconds"] else (None, job.get("previous_lp_status")))
    lower = max(individual, lp if lp is not None else individual, job.get("previous_lower", 0))
    if lower > upper:
        raise RuntimeError("The lower bound exceeds the clairvoyant schedule cost.")
    return {
        "sequence": job["sequence"], "upper": upper, "lower": lower, "individual_lower": individual,
        "schedule": schedule, "lp_status": status, "search_seconds": searched - start,
        "solver_seconds": perf_counter() - searched, "scipy_version": scipy.__version__,
    }


def main():
    request = json.load(sys.stdin)
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[setting] = "1"
    jobs = [{**job, "steps": request["steps"], "lp_seconds": request["lp_seconds"]} for job in request["jobs"]]
    with ProcessPoolExecutor(max_workers=request["workers"]) as pool:
        for result in pool.map(solve, jobs):
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
