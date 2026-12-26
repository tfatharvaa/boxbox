"""Small CPU-only regression budget. No installed race data required."""

import json
import platform
import statistics
import time
import tracemalloc

import numpy as np

from api.services.s1_simulation import simulate_s1


def main() -> None:
    drivers = [
        dict(
            driver_id=str(i),
            position=i + 1,
            completed_lap=5,
            pace_lap_time_s=90.0,
            pace_sigma_s=0.8,
            degradation_s_per_lap=0.04,
            tyre_age=5,
            gap_to_leader_s=float(i),
            laps_behind_leader=0,
        )
        for i in range(20)
    ]
    options = dict(cutoff_lap=5, max_lap=63, seed=42, samples=1000)
    timings = []
    for _ in range(6):
        start = time.perf_counter()
        result = simulate_s1(drivers, **options)
        timings.append(time.perf_counter() - start)
    tracemalloc.start()
    simulate_s1(drivers, **(options | {"samples": 10000}))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    median = statistics.median(timings[1:])
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                numpy=np.__version__,
                platform=platform.platform(),
                drivers=len(drivers),
                **options,
                cold_seconds=timings[0],
                warm_median_seconds=median,
                warm_max_seconds=max(timings[1:]),
                traced_peak_bytes_10000=peak,
            )
        )
    )
    if not np.isclose(sum(row["win_probability"] for row in result["results"]), 1):
        raise SystemExit("Invalid win distribution")
    if median >= 3 or peak > 64 * 1024**2:
        raise SystemExit("Quick simulation latency or large simulation allocation budget exceeded")


if __name__ == "__main__":
    main()
