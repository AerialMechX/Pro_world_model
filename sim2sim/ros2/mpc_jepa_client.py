"""Nonblocking MPC socket client. ROS publishing never waits for optimization."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import struct
import time
import numpy as np

class MPCClient:
    def __init__(self, connection, header):
        self.connection, self.header = connection, header
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mpc_socket")
        self.pending = None
        self.last = None
        self.last_submit = -float("inf")
        self.last_submit_wall = -float("inf")
        self.generation = 0
        self.reset_next = True
        self.error = "warming_up"

        self.epoch = None

    def reset(self):
        self.last = None
        self.generation += 1
        self.last_submit = -float("inf")
        self.reset_next = True

    def _exchange(self, packet, stamp, wall_stamp, generation):
        self.connection.sendall(struct.pack("<I", packet.size)+packet.astype("<f4").tobytes())
        result = bytearray()
        while len(result) < 32:
            chunk = self.connection.recv(32-len(result))
            if not chunk:
                raise ConnectionError("MPC server disconnected")
            result.extend(chunk)
        values = np.frombuffer(result, dtype="<f4")
        if values[7] < .5 or not np.isfinite(values).all():
            return stamp, None, float(values[6]), wall_stamp, generation
        return stamp, values[:6].astype(float), float(values[6]), wall_stamp, generation

    def request(self, observations, past, state, preview, now):
        if self.pending is not None and self.pending.done():
            try:
                result = self.pending.result()
                if result[4] == self.generation:
                    self.last = result
                    self.error = "ok" if self.last[1] is not None else "planner_rejected"
            except (ConnectionError, OSError) as error:
                self.last, self.error = None, str(error)
            self.pending = None

        if self.pending is None and now-self.last_submit >= self.header["replan_period"]-.5*self.header.get("control_period", .01):
            if self.epoch is None:
                self.epoch = now
            packet = np.concatenate((observations.ravel(), past.ravel(), state, preview.ravel(),
                                     [now - self.epoch, self.reset_next]))
            self.last_submit, self.last_submit_wall = now, time.monotonic()
            self.pending = self.pool.submit(self._exchange, packet, now, self.last_submit_wall, self.generation)
            self.reset_next = False
        if self.last is None or self.last[1] is None:
            return None
        if now-self.last[0] > self.header["max_command_age"] or time.monotonic()-self.last[3] > .5:
            self.error = "stale_solution"
            return None
        return self.last[1], self.last[2]

    def close(self):
        self.connection.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
