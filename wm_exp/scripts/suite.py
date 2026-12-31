#!/usr/bin/env python
"""Closed-loop test suite in the base repository's training simulator, and its scoring.

The suite is 336 flights of 12 s: 6 scenarios x (the nominal plant, 30 randomized plants ``--domain id``, 20 boundary
plants ``--domain boundary``) at the config's flight seed 17, plus the nominal plant with flight seeds 18-22 in every
scenario. Every flight is ``onboard/wm_planner.py simulate`` with latency 3.

``run`` flies the suite for one model and skips flights whose result exists, so an interrupted suite continues where
it stopped. ``score`` prints, per
suite, the median position error (cm) on the flights every listed suite finished, the lost flights and the planner
step time, and the paired median difference of every suite against the first one (95% bootstrap interval).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = ["hover_free_flight", "simultaneous_vehicle_arm_motion", "independent_arm_motion", "payload_transport",
             "release", "aggressive_coupled_manoeuvres"]
DOMAINS = [("nominal", 0)] + [("id", s) for s in range(30)] + [("boundary", s) for s in range(20)]
NOMINAL_SEEDS = [18, 19, 20, 21, 22]
GROUPS = {"randomized": lambda k: k[1] == "id" and k[3] == 17,
          "boundary": lambda k: k[1] == "boundary" and k[3] == 17,
          "nominal": lambda k: k[1] == "nominal"}


def flights():
    out = [(sc, d, k, None) for sc in SCENARIOS for d, k in DOMAINS]
    return out + [(sc, "nominal", 0, f) for sc in SCENARIOS for f in NOMINAL_SEEDS]


def run(args) -> int:
    if args.variant:
        w = REPO / "weights" / args.variant / f"seed{args.seed}"
        args.run, args.checkpoint = args.run or w / "jepa", args.checkpoint or w / "prober/wholebody_best.pt"
    if not (args.run and args.checkpoint):
        sys.exit("give --variant (and --seed) or --run and --checkpoint")
    todo = flights()[: args.limit] if args.limit else flights()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {"run": str(args.run.resolve()), "checkpoint": str(args.checkpoint.resolve()),
                "config": str(args.config.resolve()), "latency_steps": args.latency_steps}
    saved = args.out / "suite.json"
    if saved.exists() and json.loads(saved.read_text()) != settings:
        sys.exit(f"{args.out} holds a suite with other settings ({saved}); continue it with those or use another --out")
    saved.write_text(json.dumps(settings, indent=1) + "\n")

    def one(f):
        sc, d, k, fs = f
        sim = args.out / (f"{sc}_{d}{k}" if fs is None else f"nominal_seeds/{sc}_{d}{k}_s{fs}")
        if list(sim.glob("*_s*.json")):
            return sim, "done before"
        sim.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(REPO / "onboard/wm_planner.py"), "simulate", "--model", "wholebody",
               "--config", str(args.config.resolve()), "--run", str(args.run.resolve()),
               "--checkpoint", str(args.checkpoint.resolve()), "--device", "cpu", "--threads", "1",
               "--scenario", sc, "--domain", d, "--domain-seed", str(k), "--latency-steps", str(args.latency_steps),
               "--sim-dir", str(sim.resolve())] + ([] if fs is None else ["--seed", str(fs)])
        t0 = time.time()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        (sim / "stdout.txt").write_text(p.stdout[-5000:] + "\n--- stderr\n" + p.stderr[-5000:])
        return sim, f"exit {p.returncode} ({'lost' if p.returncode == 1 else 'ok' if p.returncode == 0 else 'error'}) {time.time() - t0:.0f} s"

    with ThreadPoolExecutor(args.jobs) as pool:
        for n, (sim, msg) in enumerate(pool.map(one, todo), 1):
            print(f"[{n}/{len(todo)}] {sim.relative_to(args.out)}: {msg}", flush=True)
    return 0


def load(suite: Path):
    """(scenario, plant group, plant seed, flight seed) -> (position RMSE cm or None if lost, planner step p50 ms)."""
    out = {}
    for f in list(suite.glob("*/*_s*.json")) + list(suite.glob("nominal_seeds/*/*_s*.json")):
        r = json.loads(f.read_text())
        k = (r["scenario"], r["plant"]["group"], int(r["plant"].get("seed", 0)), int(r["seed"]))
        step = r.get("solve_ms_p50_p95_max")
        out[k] = (None if r["failed"] else float(r["position_rmse_cm"]), step[0] if step else None)
    return out


def ci(d, n=4000):
    rng = random.Random(0)
    b = sorted(st.median(rng.choices(d, k=len(d))) for _ in range(n))
    return round(b[int(0.025 * n)], 2), round(b[int(0.975 * n)], 2)


def score(args) -> int:
    data = {s: load(s) for s in args.suites}
    for s, d in data.items():
        print(f"{s}: {len(d)} of 336 flights")
    keys = sorted(set.intersection(*(set(d) for d in data.values())))
    for g, f in GROUPS.items():
        ks = [k for k in keys if f(k)]
        common = [k for k in ks if all(d[k][0] is not None for d in data.values())]
        print(f"\n{g}: {len(ks)} flights, {len(common)} finished by every suite")
        ref = data[args.suites[0]]
        for s, d in data.items():
            lost = sum(d[k][0] is None for k in ks)
            med = st.median(d[k][0] for k in common) if common else float("nan")
            line = f"  {str(s):40s} median {med:5.2f} cm  lost {lost:3d}"
            if s != args.suites[0]:
                x = [d[k][0] - ref[k][0] for k in ks if d[k][0] is not None and ref[k][0] is not None]
                if x:
                    line += f"  vs first: {st.median(x):+.2f} cm {list(ci(x))}, better on {sum(v < 0 for v in x)}/{len(x)}"
            print(line)
    print("\nplanner step p50 (median over flights):")
    for s, d in data.items():
        steps = [v[1] for v in d.values() if v[1] is not None]
        print(f"  {str(s):40s} {st.median(steps):.2f} ms" if steps else f"  {s}: no timing")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="fly the suite for one model")
    r.add_argument("--variant", help="a folder in weights/, with --seed")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--run", type=Path, help="world-model run folder (instead of --variant)")
    r.add_argument("--checkpoint", type=Path, help="whole-body prober (instead of --variant)")
    r.add_argument("--config", type=Path, default=REPO / "config/flight/flight.yaml")
    r.add_argument("--latency-steps", type=int, default=3)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--jobs", type=int, default=4, help="flights in parallel (one CPU core each)")
    r.add_argument("--limit", type=int, help="only the first N flights")
    s = sub.add_parser("score", help="medians, lost flights, step time and paired differences")
    s.add_argument("suites", type=Path, nargs="+")
    args = parser.parse_args()
    return run(args) if args.command == "run" else score(args)


if __name__ == "__main__":
    sys.exit(main())
