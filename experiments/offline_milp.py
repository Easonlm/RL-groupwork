"""Time-indexed offline scheduling MILP and its SciPy/HiGHS worker."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter


def solve(job):
    import scipy
    from experiments.offline_schedule_bounds import solve_compact
    from experiments.offline_schedule_search import improve_incumbent

    start_clock = perf_counter()
    incumbent, incumbent_schedule = improve_incumbent(job, job.get("heuristic_steps", 0))
    bound, upper, schedule, columns, lp_bound = solve_compact(
        job, incumbent_schedule, incumbent, job["time_limit"])
    return {
        "status": "optimal" if bound == upper else "time_limit",
        "lower": bound, "upper": upper, "schedule": schedule,
        "heuristic_upper": incumbent, "lp_lower": lp_bound,
        "seconds": perf_counter() - start_clock, "scipy_version": scipy.__version__,
        "columns": columns,
    }


def main():
    request = json.load(sys.stdin)
    # Let multiple instances share the machine without nested solver pools.
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[setting] = "1"
    if request["workers"] == 1:
        results = list(map(solve, request["jobs"]))
    else:
        with ProcessPoolExecutor(max_workers=request["workers"]) as executor:
            results = list(executor.map(solve, request["jobs"]))
    json.dump(results, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
