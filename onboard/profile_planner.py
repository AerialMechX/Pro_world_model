#!/usr/bin/env python3
"""Per-stage solve time of the flight controller on this computer.

    cd mpc && python profile_planner.py                     # in the package: its model and flight config
    python onboard/profile_planner.py --run runs/jepa --checkpoint runs/prober/wholebody_best.pt   # repository

Run it from the folder that holds mpc.py. The first run compiles the numba learned pass (about a minute).
The inputs are a fixed hover; each solve's own command is fed back as the last applied command, as in flight.
"total" is what a request waits for (the server adds ~0.2 ms of socket and input handling).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/flight_armfrozen.yaml")
    p.add_argument("--run", default="model/jepa")
    p.add_argument("--checkpoint", default="model/prober/wholebody_best.pt")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--period-ms", type=float, default=40.0,
                   help="one request every this many ms, as the flight client (0: back to back)")
    p.add_argument("--repeats", type=int, default=200)
    a = p.parse_args()

    import numpy as np
    import torch
    torch.set_num_threads(a.threads)
    from mpc import WorldContext, benchmark_inputs, load_vehicle, make_planner, read_config

    config = read_config(Path(a.config))
    sheet, _ = load_vehicle(config)
    world = WorldContext(Path(a.run), config, "cpu")
    planner, _ = make_planner("wholebody", Path(a.checkpoint), world, config, sheet, "cpu")
    print(f"torch {torch.__version__}, {platform.machine()}, {os.cpu_count()} cores, {Path(a.config).name}: "
          f"{config.solver}, learned pass {config.learned_backend}, threads {a.threads}", flush=True)
    state, observations, past, reference = benchmark_inputs(world, config)
    past = np.array(past, dtype=np.float32, copy=True)

    def solve():
        _, info = planner.plan(state, observations, past, reference)
        if planner.last_plan is not None:            # the command that flies next, as the client logs it
            past[:-1] = past[1:]
            past[-1, :6] = planner.last_plan[planner.block].cpu().numpy()
        return info

    started = time.perf_counter()
    for _ in range(5):                               # compiles on the first call
        solve()
    print(f"warm-up {time.perf_counter() - started:.1f} s", flush=True)
    rows, next_request = [], time.perf_counter()
    for _ in range(a.repeats):
        if a.period_ms > 0:                          # the client's cadence: idle time between requests
            next_request += a.period_ms / 1000
            time.sleep(max(0.0, next_request - time.perf_counter()))
        info = solve()
        rows.append({**info["timing_ms"], "total": info["solve_ms"]})
    order = ["input_and_encoder", "warm_start", "rollout_and_prober", "conversion", "solve", "solver_setup",
             "ocp_solve", "total", "acados_linearization", "acados_qp", "acados_qp_iterations"]
    print(f"\n{'stage':24s} {'median':>9s} {'p99':>9s}")
    summary = {}
    for name in [n for n in order if n in rows[0]]:
        values = np.array([r[name] for r in rows], dtype=float)
        summary[name] = {"median": float(np.median(values)), "p99": float(np.percentile(values, 99))}
        unit = "" if name.endswith("iterations") else " ms"
        print(f"{name:24s} {summary[name]['median']:8.2f}{unit} {summary[name]['p99']:8.2f}{unit}")
    print(json.dumps({"config": a.config, "threads": a.threads, "summary": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
