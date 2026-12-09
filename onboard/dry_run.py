#!/usr/bin/env python3
"""Dry run: a recorded flight replayed through the running MPC server, as the flight client sends it.

    python dry_run.py                     # the server must be listening on 127.0.0.1:5765
    python dry_run.py --loops 4           # longer
    python dry_run.py --recording PATH    # another recording

The recording is a Gazebo flight of the same model and flight config: the server's request log
(<run>_processes/mpc_diagnostics.npz). Sensor inputs are replayed as recorded; the command history carries this
server's own answers, as in flight. Requests go out at the client's 40 ms cadence and the answer time is measured
as the client sees it. On the vehicle, run it with the VIO, the DDS agent and arm_follow.py running: it measures
the planner under the real load. Nothing is sent to PX4.
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import time
from pathlib import Path

import numpy as np

# Answer times the flight config (solve_delay_steps 8) was validated with in Gazebo: 14-22 ms plus jitter.
ANSWER_WINDOW_MS = {8: (13.5, 25.0)}


def receive(connection, size):
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            raise ConnectionError("MPC server closed the connection")
        data.extend(chunk)
    return bytes(data)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=5765)
    p.add_argument("--loops", type=int, default=1, help="replays of the recording")
    p.add_argument("--recording", default=str(Path(__file__).with_name("recording.npz")))
    a = p.parse_args()

    r = np.load(a.recording, allow_pickle=False)
    names = ([str(x) for x in r["observation_names"]] if "observation_names" in r.files
             else json.loads(str(r["header_json"]))["observation_names"])
    command = r["command"].astype(np.float32)               # the answers, exactly as the client received them
    state = r["state"][:, :10].astype(np.float32)           # position, velocity, attitude as the client sends them
    n = len(r["time"])
    # Where each recorded answer appears in later command histories: those rows get this server's answer instead,
    # so it always sees its own commands fed back.
    answered = {command[j].tobytes(): j for j in range(n)}
    substitutions = [[(row, answered[x[:6].tobytes()]) for row, x in enumerate(r["past_actions"][i])
                      if answered.get(x[:6].tobytes(), n) < i] for i in range(n)]
    try:
        connection = socket.create_connection(("127.0.0.1", a.port), timeout=5.0)
    except OSError as error:
        print(f"no MPC server on 127.0.0.1:{a.port} ({error}): start it first")
        return 1
    line = b""
    while not line.endswith(b"\n"):
        line += receive(connection, 1)
    header = json.loads(line.decode())
    connection.settimeout(None)
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if list(header["observation_names"]) != names or header["history"] != r["observations"].shape[1] \
            or header["horizon"] != r["reference"].shape[1]:
        print("the server's model does not match the recording (other world model or horizon)")
        return 1
    period = header["replan_period"]
    print(f"{a.recording}\n{n} requests per loop, {a.loops} loop(s), one every {period * 1000:.0f} ms", flush=True)

    answer, ok, commands, behind = [], [], [], 0
    for _ in range(a.loops):
        live = command.copy()                                # this loop's answers so far
        next_request = time.perf_counter()
        for i in range(n):
            next_request += period
            wait = next_request - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                behind += 1                                  # the previous answer came later than one period
                next_request = time.perf_counter()
            past = r["past_actions"][i].copy()
            for row, j in substitutions[i]:
                past[row, :6] = live[j]
            packet = np.concatenate((r["observations"][i].ravel(), past.ravel(), state[i],
                                     r["reference"][i].ravel(), [r["time"][i], float(i == 0)])).astype("<f4")
            sent = time.perf_counter()
            connection.sendall(struct.pack("<I", packet.size) + packet.tobytes())
            values = np.frombuffer(receive(connection, 32), dtype="<f4")
            answer.append((time.perf_counter() - sent) * 1000)
            ok.append(bool(values[7] > 0.5) and bool(np.isfinite(values[:6]).all()))
            commands.append(values[:6].copy())
            if ok[-1]:
                live[i] = values[:6]
    connection.close()

    answer, ok, commands = np.array(answer), np.array(ok), np.array(commands)
    print(f"\nanswer time: median {np.median(answer):.1f} ms, p99 {np.percentile(answer, 99):.1f} ms, "
          f"max {answer.max():.1f} ms ({len(answer)} requests)")
    reference = np.tile(command, (a.loops, 1))[ok]
    difference = np.abs(commands[ok] - reference).max(0) if ok.any() else np.full(6, np.nan)
    print(f"refused requests: {(~ok).sum()} | requests sent late (previous answer > {period * 1000:.0f} ms): {behind}")
    print(f"largest command difference from the recorded flight: rates {difference[:3].max():.3f} rad/s, "
          f"thrust {difference[3]:.2f} N, joints {difference[4:].max():.3f} rad")

    delay = header["config"]["solve_delay_steps"]
    median, p99 = np.median(answer), np.percentile(answer, 99)
    checks = [("no refused requests", ok.all()),
              ("commands as recorded (rates < 0.05 rad/s, thrust < 0.5 N, joints < 0.02 rad)",
               bool(difference[:3].max() < 0.05 and difference[3] < 0.5 and difference[4:].max() < 0.02))]
    if delay in ANSWER_WINDOW_MS:
        low, high = ANSWER_WINDOW_MS[delay]
        checks.insert(0, (f"answer time median {median:.1f} ms, p99 {p99:.1f} ms within {low}-{high} ms "
                          f"(solve_delay_steps {delay})", median >= low and p99 <= high))
    print()
    for text, passed in checks:
        print(f"  [{'ok' if passed else 'FAIL'}] {text}")
    print("DRY RUN: OK" if all(c for _, c in checks) else "DRY RUN: CHECK THE FAILED LINES")
    return 0 if all(c for _, c in checks) else 2


if __name__ == "__main__":
    raise SystemExit(main())
