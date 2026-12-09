"""Socket transport for the controller implemented in ../mpc.py."""
from __future__ import annotations

from dataclasses import asdict
import atexit
import json
import signal
import socket
import struct
import sys
import time

import numpy as np
import torch

def serve(args, config, device):
    from mpc import WorldContext, benchmark_inputs, load_vehicle, make_planner, sha256, state_from_inputs
    from sim2sim.transport import receive

    sheet, _ = load_vehicle(config)
    world = WorldContext(args.run, config, device)
    default = {"jepa": "physical_best.pt", "wholebody": "wholebody_best.pt"}.get(args.model)
    planner, path = make_planner(args.model, args.checkpoint or (args.output/default if default else None),
                                 world, config, sheet, device)
    print(f"Warming MPC {args.model} on {device}", flush=True)
    for _ in range(3):
        planner.plan(*benchmark_inputs(world, config))
    planner.reset()
    H, O, U = world.history, len(world.names), config.horizon
    sizes = (H*O, H*7, 10, U*13, 2)
    header = {"kind": "mpc_jepa", "model": args.model, "history": H, "horizon": U,
              "observation_names": world.names, "action_names": world.action_names,
              "targets": ["body_rate_x", "body_rate_y", "body_rate_z", "collective_thrust", "joint_1", "joint_2"],
              "units": ["rad/s", "rad/s", "rad/s", "N", "rad", "rad"], "control_period": config.dt,
              "replan_period": config.dt*config.replan_steps, "max_command_age": .15,
              "integral_bound": [0., 0., 0.], "world_origin": world.origin, "config": asdict(config),
              "physical_checkpoint": str(path.resolve()) if path is not None else None,
              "physical_sha256": sha256(path) if path is not None else None}
    args.output.mkdir(parents=True, exist_ok=True)
    diagnostic_path = args.log or args.output/f"server_{args.model}.jsonl"
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    requests = {k: [] for k in ("time", "observations", "past_actions", "state", "reference", "command")}
    def save_requests():
        if requests["time"]:
            np.savez_compressed(diagnostic_path.with_suffix(".npz"), **{k: np.asarray(v) for k, v in requests.items()},
                                header_json=json.dumps(header))
    atexit.register(save_requests)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port)); server.listen(1)
    signal.signal(signal.SIGTERM, lambda *_: (server.close(), sys.exit(0)))
    print(f"MPC {args.model} on {device}; world {world.origin}; head {header['physical_checkpoint']}; listening on 127.0.0.1:{args.port}", flush=True)
    with diagnostic_path.open("w") as log:
        log.write(json.dumps({"header": header})+"\n"); log.flush()
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                break
            planner.reset()
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with connection:
                connection.sendall(json.dumps(header).encode()+b"\n")
                try:
                    while True:
                        count = receive(connection, 4)
                        if count is None:
                            break
                        if struct.unpack("<I", count)[0] != sum(sizes):
                            raise ValueError("incorrect MPC request dimensions")
                        packet = receive(connection, sum(sizes)*4)
                        if packet is None:
                            break
                        arrays = np.split(np.frombuffer(packet, dtype="<f4").copy(), np.cumsum(sizes)[:-1])
                        observations, past = arrays[0].reshape(H, O), arrays[1].reshape(H, 7)
                        preview, control = arrays[3].reshape(U, 13), arrays[4]
                        if control[1] > .5:
                            planner.reset()
                        state = state_from_inputs(observations, past, arrays[2], world.names, config)
                        started = time.perf_counter()
                        try:
                            action, info = planner.plan(state, observations, past, preview, now=float(control[0]))
                        except (ValueError, RuntimeError) as error:
                            action, info = None, {"reason": str(error)}
                        elapsed = (time.perf_counter()-started)*1000
                        if elapsed < args.min_answer_ms:       # simulation tests: the answer time of a slower computer
                            time.sleep((args.min_answer_ms-elapsed)/1000)
                            elapsed = (time.perf_counter()-started)*1000
                        response = np.r_[action if action is not None else np.full(6, np.nan), elapsed, float(action is not None)]
                        connection.sendall(response.astype("<f4").tobytes())
                        if hasattr(planner, "prepare_next"):
                            planner.prepare_next()      # precompute_coefficients: next solve's learned pass, off the request
                        for key, value in (("time", float(control[0])), ("observations", observations), ("past_actions", past),
                                           ("state", state), ("reference", preview), ("command", response[:6])):
                            requests[key].append(value)
                        info.pop("plan", None); info.pop("predicted_states", None)
                        info.update(sim_time=float(control[0]), total_ms=elapsed,
                                    action=action.tolist() if action is not None else None,
                                    cuda_peak_memory_mb=torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None)
                        log.write(json.dumps(info)+"\n"); log.flush()
                except (ConnectionError, OSError, ValueError) as error:
                    print(f"client disconnected: {error}", flush=True)
    return 0
