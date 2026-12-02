"""Certify a lower bound with a compact time-indexed scheduling relaxation."""
from math import ceil

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_array, vstack


def solve_compact(job, incumbent_schedule, incumbent_cost, time_limit):
    tasks, nodes, anchor = job["tasks"], job["nodes"], job["anchor"]
    # Keep starts through the latest start in the incumbent. A later start
    # pays its earliest possible cost, but uses no modeled resources.
    cutoff = max(row["start"] for row in incumbent_schedule) + 10
    horizon = cutoff - anchor + max(p for task in tasks for p in task["durations"] if p)
    capacity = np.empty((len(nodes), 2, horizon))
    for node, spec in enumerate(nodes):
        capacity[node, 0] = spec["cpu"]
        capacity[node, 1] = spec["memory"]
    for row in job["running"]:
        capacity[row["node"], 0, :row["finish"] - anchor] -= row["cpu"]
        capacity[row["node"], 1, :row["finish"] - anchor] -= row["memory"]

    limits = list(capacity.ravel())
    covers = {}
    for node in range(len(nodes)):
        for resource, key in enumerate(("cpu", "memory")):
            eligible = [task[key] for task in tasks if task["durations"][node] is not None]
            free = capacity[node, resource].astype(int)
            for unit in sorted(set(eligible) - {1}):
                counts = free // unit
                ticks = np.flatnonzero((free % unit > 0) & (counts < sum(q // unit for q in eligible)))
                if ticks.size:
                    row_ids = np.full(horizon, -1, dtype=int)
                    row_ids[ticks] = np.arange(len(limits), len(limits) + len(ticks))
                    covers.setdefault((node, resource), []).append((unit, row_ids))
                    limits.extend(counts[ticks])

    cost, choices, owners, rows, cols, values = [], [], [], [], [], []
    for i, task in enumerate(tasks):
        release = max(0, task["arrival"] - anchor)
        demands = task["cpu"], task["memory"]
        for node, duration in enumerate(task["durations"]):
            if duration is None:
                continue
            blocked = np.any(capacity[node] < np.array(demands)[:, None], axis=0)
            cuts = np.r_[0, np.cumsum(blocked)]
            first = release + int(np.searchsorted(cuts[release:], cuts[-1], side="left"))
            # Capacity only increases as the fixed running tasks finish.
            for start in range(first, cutoff - anchor + 1):
                col = len(cost)
                cost.append(anchor + start + duration - task["arrival"])
                choices.append((node, anchor + start, anchor + start + duration))
                owners.append(i)
                for resource, demand in enumerate(demands):
                    offset = (2 * node + resource) * horizon
                    rows.extend(range(offset + start, offset + start + duration))
                    cols.extend([col] * duration)
                    values.extend([demand] * duration)
                    for unit, row_ids in covers.get((node, resource), ()):
                        if demand >= unit:
                            active = row_ids[start:start + duration]
                            active = active[active >= 0]
                            rows.extend(active.tolist())
                            cols.extend([col] * len(active))
                            values.extend([demand // unit] * len(active))
        owners.append(i)
        choices.append(None)
        cost.append(max(cutoff + 1, task["arrival"]) - task["arrival"]
                    + min(p for p in task["durations"] if p))
    owners = np.asarray(owners, dtype=np.int32)
    costs = np.asarray(cost, dtype=float)
    limits = np.asarray(limits, dtype=float)
    assignment = coo_array((np.ones(len(cost)), (owners, np.arange(len(cost), dtype=np.int32))),
                           shape=(len(tasks), len(cost))).tocsc()
    resource = coo_array((np.asarray(values, dtype=float), (np.asarray(rows, dtype=np.int32),
                         np.asarray(cols, dtype=np.int32))), shape=(len(limits), len(cost))).tocsc()
    lp = linprog(costs, A_ub=resource, b_ub=limits, A_eq=assignment, b_eq=np.ones(len(tasks)),
                 method="highs-ipm", options={"time_limit": min(time_limit, 6), "presolve": False})
    bound = sum(min(costs[owners == i]) for i in range(len(tasks)))
    if lp.success:
        # Repair floating-point violations of the dual column inequalities.
        resource_prices = np.minimum(lp.ineqlin.marginals, 0)
        task_prices = lp.eqlin.marginals.copy()
        excess = task_prices[owners] + resource.T @ resource_prices - costs
        corrections = np.zeros(len(tasks))
        np.maximum.at(corrections, owners, excess)
        task_prices -= corrections + 1e-6
        bound = max(bound, ceil(task_prices.sum() + limits @ resource_prices - 1e-5))
    lp_bound = int(bound)

    if bound < incumbent_cost:
        # A solution strictly worse than the incumbent cannot improve the full problem.
        matrix = vstack((assignment, resource, costs[None, :]), format="csc")
        n = len(tasks)
        result = milp(
            costs, integrality=np.ones(len(cost)), bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, np.r_[np.ones(n), np.full(len(limits) + 1, -np.inf)],
                                         np.r_[np.ones(n), limits, incumbent_cost]),
            options={"time_limit": time_limit, "mip_rel_gap": 0.0, "presolve": False},
        )
        if result.status not in (0, 1):
            raise RuntimeError(result.message)
        dual = getattr(result, "mip_dual_bound", None)
        if dual is not None and np.isfinite(dual):
            bound = max(bound, ceil(dual - 1e-5))
        if result.x is not None:
            selected = np.flatnonzero(result.x > 0.5)
            if len(selected) != n or len(set(owners[selected])) != n:
                raise RuntimeError("The MILP incumbent must assign each task exactly once.")
            if all(choices[col] is not None for col in selected):
                incumbent_cost = int(costs[selected].sum())
                if abs(incumbent_cost - result.fun) > 1e-5:
                    raise RuntimeError("The MILP incumbent objective is inconsistent.")
                incumbent_schedule = [
                    {"task_id": tasks[owners[col]]["task_id"], "node": node, "start": start, "finish": finish}
                    for col in selected for node, start, finish in (choices[col],)
                ]
    if bound > incumbent_cost:
        raise RuntimeError("Invalid compact MILP bounds.")
    return int(bound), incumbent_cost, incumbent_schedule, len(cost), lp_bound
