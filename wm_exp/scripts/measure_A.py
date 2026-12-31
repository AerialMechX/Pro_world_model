#!/usr/bin/env python
"""Measures a world model's median body-rate correction A along flights and writes the planner.json that
``wm_planner.response_G`` needs.

The planner's body-rate model is ``d(omega)/dt = (1/tau + A)(u - omega) + ...`` with A predicted by the world model.
A is logged from the last solver round of every replan, over all plan steps, in 66 flights of the training simulator
(6 scenarios x the nominal plant, randomized plants 0-4 and boundary plants 0-4, flight seed 17) flown with the
model's own tau, no response_G and 2 solver rounds; planner.json holds the per-axis median (roll, pitch, yaw).

Subcommand ``flight`` is one logged flight (used internally); the default flies all 66 and writes
``<run>/../planner.json`` (or ``--output``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = ["hover_free_flight", "simultaneous_vehicle_arm_motion", "independent_arm_motion", "payload_transport",
             "release", "aggressive_coupled_manoeuvres"]
DOMAINS = [("nominal", 0)] + [("id", s) for s in range(5)] + [("boundary", s) for s in range(5)]


def flight(argv: list[str]) -> int:
    """One simulator flight through the wrapper, logging A of the last solver round of every successful replan."""
    sys.argv = [str(REPO / "onboard/wm_planner.py"), *argv]
    sys.path.insert(0, str(REPO / "onboard"))
    import wm_planner  # noqa: F401  (installs the patches, works from the base repository)
    import mpc_acados

    records, current = [], {"rounds": None}
    learned, plan = mpc_acados.AcadosWholeBodyMPC.learned_pass, mpc_acados.AcadosWholeBodyMPC.plan

    def learned_pass(self, *args, **kwargs):
        used, states = learned(self, *args, **kwargs)
        if current["rounds"] is not None:
            current["rounds"].append(used.detach().cpu().numpy()[:, 0:3].astype(np.float32).copy())
        return used, states

    def plan_logged(self, *args, **kwargs):
        current["rounds"] = []
        chosen, info = plan(self, *args, **kwargs)
        rounds, current["rounds"] = current["rounds"], None
        if rounds and info.get("reason") == "ok":
            records.append(rounds[-1])
        return chosen, info

    mpc_acados.AcadosWholeBodyMPC.learned_pass = learned_pass
    mpc_acados.AcadosWholeBodyMPC.plan = plan_logged
    sim = Path(sys.argv[sys.argv.index("--sim-dir") + 1])
    try:
        code = wm_planner.mpc.main(sys.argv[1:])
    finally:
        if records:
            np.save(sim / "A.npy", np.concatenate(records))
    return code


def main() -> int:
    if sys.argv[1:2] == ["flight"]:
        return flight(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="world-model run folder (holds checkpoints/)")
    parser.add_argument("--checkpoint", type=Path, required=True, help="whole-body prober")
    parser.add_argument("--output", type=Path, help="default: planner.json next to the run folder")
    parser.add_argument("--work", type=Path, help="flight folders (default: a temporary folder)")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    out = args.output or args.run.resolve().parent / "planner.json"
    work = args.work or Path(tempfile.mkdtemp(prefix="measure_A_"))
    # 2 solver rounds and the model's own tau: flight_r2.yaml without its wm_planner section
    text = (REPO / "config/flight/flight_r2.yaml").read_text().split("\nwm_planner:")[0] + "\n"
    config = work / "flight_r2_own_tau.yaml"
    work.mkdir(parents=True, exist_ok=True)
    config.write_text(text)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def one(f):
        sc, d, k = f
        sim = work / f"{sc}_{d}{k}"
        sim.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "flight", "simulate", "--model", "wholebody",
               "--config", str(config), "--run", str(args.run.resolve()), "--checkpoint", str(args.checkpoint.resolve()),
               "--device", "cpu", "--threads", "1", "--scenario", sc, "--domain", d, "--domain-seed", str(k),
               "--latency-steps", "3", "--sim-dir", str(sim)]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        (sim / "stdout.txt").write_text(p.stdout[-5000:] + "\n--- stderr\n" + p.stderr[-5000:])
        return sim, p.returncode

    todo = [(sc, d, k) for sc in SCENARIOS for d, k in DOMAINS]
    with ThreadPoolExecutor(args.jobs) as pool:
        for n, (sim, code) in enumerate(pool.map(one, todo), 1):
            print(f"[{n}/{len(todo)}] {sim.name}: exit {code}", flush=True)
    logs = [np.load(p) for p in sorted(work.glob("*/A.npy"))]
    if not logs:
        sys.exit("no flight logged A; see the stdout.txt files in " + str(work))
    A = np.concatenate(logs)
    result = {"A_median": [round(float(v), 2) for v in np.median(A, 0)],
              "about": f"median body-rate correction A (roll, pitch, yaw, 1/s) along {len(logs)} simulated flights; "
                       "planner tau = 1 / (response_G - A_median)"}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"A_median {result['A_median']} from {len(A)} plan steps of {len(logs)} flights -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
