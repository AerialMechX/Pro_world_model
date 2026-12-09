"""Whole-body acados OCP with one stage per held command (``solver: acados_block``).

Each stage chains the prober's step equations (mpc_acados.symbolic_model) over the ``replan_steps`` ticks one
command is held, with each tick's own learned coefficients. The first ``solve_delay_steps`` ticks are pinned to
the commands already flying: they are simulated before the QP, which starts from the state at the first free
tick. Weights, slack penalties and cost scaling are those of mpc_acados, so the optimum is the same.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
from pathlib import Path
import time

import numpy as np
from numba import njit

from mpc_acados import (AcadosWholeBodyMPC, BIG, NH_STATE, NP, NU, NX, NY_E, OFFSET, PARAMETERS, ROOT, SLEW_SCALE,
                        _load_libraries, symbolic_model)

NC = 30
COMMON = [name for name, _ in PARAMETERS if name not in ("c", "p_ref")]
PER_TICK = NC + 3 + 1                       # coefficients, position reference, active


def block_layout(block: int):
    """Offsets of the block-stage parameter vector: per tick (c, p_ref, active), then the common parameters."""
    common, start = {}, block * PER_TICK
    for name, size in PARAMETERS:
        if name in COMMON:
            common[name] = slice(start, start + size)
            start += size
    return common, start


def symbolic_block_model(dt: float, rate_delay: int, joint_delay: int, block: int, limit_stride: int = 1):
    """``limit_stride``: soft state limits on the ticks i % limit_stride == 0 of each block (1: every tick)."""
    import casadi as ca
    sym = symbolic_model(dt, rate_delay, joint_delay)
    step = ca.Function("step", [sym["x"], sym["u"], sym["p"]], [sym["x_next"], sym["residual_e"], sym["h_e"]])
    common, npb = block_layout(block)
    x, u, pb = ca.SX.sym("x", NX), ca.SX.sym("u", NU), ca.SX.sym("p", npb)
    tracking, limits, xi = [], [], x
    for i in range(block):
        base = i * PER_TICK
        c, p_ref, active = pb[base:base + NC], pb[base + NC:base + NC + 3], pb[base + NC + 3]
        parts = {"c": c, "p_ref": p_ref, **{name: pb[common[name]] for name in COMMON}}
        p_tick = ca.vertcat(*[parts[name] for name, _ in PARAMETERS])
        x_next, track, lim = step(xi, u, p_tick)
        tracking.append(track)
        if i % limit_stride == 0:
            limits.append(lim)
        xi = xi + active * (x_next - xi)          # inactive ticks (past the horizon) hold the state
    held = x[18:24]
    p_end = ca.vertcat(*[pb[0:NC] if name == "c" else pb[NC:NC + 3] if name == "p_ref" else pb[common[name]]
                         for name, _ in PARAMETERS])
    _, track_e, lim_e = step(x, ca.DM.zeros(NU), p_end)
    return {"x": x, "u": u, "p": pb, "x_next": xi,
            "residual": ca.vertcat(*tracking, u[0:3], (u - held) / SLEW_SCALE), "residual_e": track_e,
            "h": ca.vertcat(u - held, *limits), "h_e": lim_e, "np": npb}


def build_block_solver(stages: int, dt: float, block: int, rate_delay: int, joint_delay: int, cond_n: int = 0,
                       limit_stride: int = 1, directory: Path | None = None):
    import casadi as ca  # noqa: F401
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
    source = (inspect.getsource(symbolic_model) + inspect.getsource(symbolic_block_model)
              + inspect.getsource(build_block_solver) + repr((NX, NU, NP, PARAMETERS, PER_TICK)))
    key = hashlib.sha256(f"{source}{stages}{dt}{block}{rate_delay}{joint_delay}{cond_n}{limit_stride}".encode()).hexdigest()[:12]
    directory = Path(directory or ROOT / "runs/acados_build") / f"block_{key}"
    sym = symbolic_block_model(dt, rate_delay, joint_delay, block, limit_stride)
    model = AcadosModel()
    model.name = f"wbblock_{key}"
    model.x, model.u, model.p = sym["x"], sym["u"], sym["p"]
    model.disc_dyn_expr = sym["x_next"]
    model.cost_y_expr, model.cost_y_expr_e = sym["residual"], sym["residual_e"]
    model.con_h_expr_0, model.con_h_expr, model.con_h_expr_e = sym["h"], sym["h"], sym["h_e"]
    ny = sym["residual"].shape[0]
    nh = NU + NH_STATE * len(range(0, block, limit_stride))
    ocp = AcadosOcp()
    ocp.model = model
    ocp.solver_options.N_horizon = stages
    ocp.solver_options.tf = stages * block * dt
    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.nlp_solver_type = "SQP_RTI"
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_cond_N = cond_n if cond_n else stages
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    ocp.solver_options.levenberg_marquardt = 1e-3
    ocp.solver_options.qp_solver_iter_max = 30
    ocp.solver_options.print_level = 0
    # mpc_acados scales its per-tick stages by the time step (0.01 s) and the terminal by 1: keep that per tick.
    ocp.solver_options.cost_scaling = np.r_[np.full(stages, dt), 1.0]
    ocp.cost.cost_type, ocp.cost.cost_type_e = "NONLINEAR_LS", "NONLINEAR_LS"
    ocp.cost.W, ocp.cost.W_e = np.eye(ny), np.eye(NY_E)
    ocp.cost.yref, ocp.cost.yref_e = np.zeros(ny), np.zeros(NY_E)
    ocp.parameter_values = np.zeros(sym["np"])
    ocp.constraints.x0 = np.zeros(NX)
    ocp.constraints.idxbu = np.arange(NU)
    ocp.constraints.lbu, ocp.constraints.ubu = -BIG * np.ones(NU), BIG * np.ones(NU)
    for suffix, n in (("_0", nh), ("", nh), ("_e", NH_STATE)):
        setattr(ocp.constraints, "lh" + suffix, -BIG * np.ones(n))
        setattr(ocp.constraints, "uh" + suffix, BIG * np.ones(n))
    ocp.constraints.idxsh_0 = np.arange(NU, nh)
    ocp.constraints.idxsh = np.arange(NU, nh)
    ocp.constraints.idxsh_e = np.arange(NH_STATE)
    for suffix, n in (("_0", nh - NU), ("", nh - NU), ("_e", NH_STATE)):
        for name, value in (("zl", 1e3), ("zu", 1e3), ("Zl", 1e2), ("Zu", 1e2)):
            setattr(ocp.cost, name + suffix, value * np.ones(n))
    ocp.code_gen_options.code_export_directory = str(directory / "c_generated_code")
    built = (directory / "built").exists()
    directory.mkdir(parents=True, exist_ok=True)
    _load_libraries()
    cwd = os.getcwd()
    try:
        os.chdir(directory)
        solver = AcadosOcpSolver(ocp, json_file=str(directory / "ocp.json"), generate=not built, build=not built,
                                 verbose=False)
    finally:
        os.chdir(cwd)
    (directory / "built").touch()
    return solver, directory


@njit(cache=True)
def _simulate(x0, commands, p, dt, rate_delay, joint_delay, o_c, o_tau, o_alpha, o_wn, o_zeta, o_j0, o_mass,
              o_jl, o_ju, o_dist):
    """States x_0..x_n (n+1, 24) under ``commands`` (n, 6): mpc_acados.symbolic_model in float64."""
    n = commands.shape[0]
    out = np.empty((n + 1, x0.shape[0]))
    out[0] = x0
    x = x0.copy()
    for k in range(n):
        u = commands[k]
        pk = p[k]
        c = pk[o_c:o_c + 30]
        held = x[18:24]
        rc = held[0:4] if rate_delay else u[0:4]
        jc = held[4:6] if joint_delay else u[4:6]
        j, jd, w, q = x[13:15], x[15:17], x[10:13], x[6:10]
        qdd = np.empty(2)
        nj = np.empty(2)
        for i in range(2):
            wn, ze = pk[o_wn + i], pk[o_zeta + i]
            qdd[i] = wn ** 2 * (jc[i] - j[i]) - 2 * ze * wn * jd[i] + c[27 + i]
            nj[i] = min(max(j[i] + (jd[i] + qdd[i] * dt) * dt, pk[o_jl + i]), pk[o_ju + i])
        njd = (nj - j) / dt
        nw = np.empty(3)
        for a in range(3):
            e = rc[a] - w[a]
            nw[a] = w[a] + (e / pk[o_tau + a] + c[a] * e + c[3 + 2 * a] * qdd[0] + c[4 + 2 * a] * qdd[1]
                            + c[9 + 2 * a] * (j[0] - pk[o_j0]) + c[10 + 2 * a] * (j[1] - pk[o_j0 + 1])
                            + c[15 + a]) * dt
        nt = x[17] + (rc[3] - x[17]) * pk[o_alpha]
        f = np.empty(3)
        for a in range(3):
            f[a] = c[18 + 2 * a] * qdd[0] + c[19 + 2 * a] * qdd[1] + c[24 + a]
        f[2] += (1 + c[29]) * nt / pk[o_mass]
        half = 0.5 * (w + nw) * (dt * .5)
        ang = math.sqrt(half[0] ** 2 + half[1] ** 2 + half[2] ** 2 + 1e-20)
        sinc = 1 - ang ** 2 / 6 if ang < 1e-6 else math.sin(ang) / ang
        dw, dv = math.cos(ang), half * sinc
        r = np.empty(4)
        r[0] = q[0] * dw - (q[1] * dv[0] + q[2] * dv[1] + q[3] * dv[2])
        r[1] = q[0] * dv[0] + dw * q[1] + (q[2] * dv[2] - q[3] * dv[1])
        r[2] = q[0] * dv[1] + dw * q[2] + (q[3] * dv[0] - q[1] * dv[2])
        r[3] = q[0] * dv[2] + dw * q[3] + (q[1] * dv[1] - q[2] * dv[0])
        nq = r / math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2 + r[3] ** 2)
        mid = q + nq
        mid = mid / math.sqrt(mid[0] ** 2 + mid[1] ** 2 + mid[2] ** 2 + mid[3] ** 2)
        ux = 2 * (mid[2] * f[2] - mid[3] * f[1])
        uy = 2 * (mid[3] * f[0] - mid[1] * f[2])
        uz = 2 * (mid[1] * f[1] - mid[2] * f[0])
        acc = np.empty(3)
        acc[0] = f[0] + mid[0] * ux + (mid[2] * uz - mid[3] * uy) + pk[o_dist]
        acc[1] = f[1] + mid[0] * uy + (mid[3] * ux - mid[1] * uz) + pk[o_dist + 1]
        acc[2] = f[2] + mid[0] * uz + (mid[1] * uy - mid[2] * ux) - 9.81 + pk[o_dist + 2]
        nx = np.empty(x.shape[0])
        nx[0:3] = x[0:3] + x[3:6] * dt + .5 * acc * dt ** 2
        nx[3:6] = x[3:6] + acc * dt
        nx[6:10] = nq
        nx[10:13] = nw
        nx[13:15] = nj
        nx[15:17] = njd
        nx[17] = nt
        nx[18:24] = u
        x = nx
        out[k + 1] = x
    return out


def simulate(x0, commands, p, dt, rate_delay, joint_delay):
    o = lambda name: OFFSET[name].start
    return _simulate(np.ascontiguousarray(x0, dtype=np.float64), np.ascontiguousarray(commands, dtype=np.float64),
                     np.ascontiguousarray(p, dtype=np.float64), float(dt), int(rate_delay), int(joint_delay),
                     o("c"), o("tau"), o("alpha"), o("wn"), o("zeta"), o("j0"), o("mass"), o("joint_lower"),
                     o("joint_upper"), o("dist"))


class AcadosBlockMPC(AcadosWholeBodyMPC):
    """AcadosWholeBodyMPC with the block OCP: same plan()/reset() contract, plans (H, 6) per tick."""

    def _setup_solver(self):
        H, n, b, c = self.H, self.pinned, self.block, self.c
        if n >= H:
            raise ValueError("acados_block needs solve_delay_steps < horizon")
        self.starts = np.arange(n, H, b)
        self.lengths = np.minimum(b, H - self.starts)
        self.stages = len(self.starts)
        self.solver, self.solver_dir = build_block_solver(self.stages, c.dt, b, self.prober.delay,
                                                          self.prober.joint_delay, c.acados_cond_n,
                                                          c.acados_limit_stride)
        self.common_slices, self.npb = block_layout(b)
        ticks = self.starts[:, None] + np.arange(b)[None]
        self.active = (np.arange(b)[None] < self.lengths[:, None]).astype(np.float64)
        self.tick_index = np.minimum(ticks, H - 1)               # parameters of inactive ticks: any valid tick
        self.yref_ticks = np.minimum(ticks, H)                    # their residuals have weight 0
        self.block_of_tick = np.repeat(np.arange(self.stages), self.lengths)
        self.later = np.r_[self.starts[1:], H]                    # tick of each stage's start after the first
        self._set_weights()
        self._set_bounds()

    def _set_weights(self):
        c, H, b = self.c, self.H, self.block
        tracking = self._tracking_weights()
        for s, length in enumerate(self.lengths):
            ticks = np.concatenate([tracking * (i < length) for i in range(b)])
            self.solver.cost_set(s, "W", np.diag(np.r_[ticks, [length * c.command_weight] * 3,
                                                       self._slew_weights()] / H))
        self.solver.cost_set(self.stages, "W", np.diag(tracking * (1 / H + c.terminal_weight)))

    def _set_bounds(self):
        c = self.c
        slew, lower_state, upper_state = self._limits()
        free = (-BIG * np.ones(NH_STATE), BIG * np.ones(NH_STATE))
        for s, (start, length) in enumerate(zip(self.starts, self.lengths)):
            lo, hi = [-slew], [slew]
            for i in range(0, self.block, self.c.acados_limit_stride):
                tick = start + i
                on = i < length and tick > c.constraint_grace_steps
                lo.append(lower_state if on else free[0])
                hi.append(upper_state if on else free[1])
            self.solver.constraints_set(s, "lh", np.concatenate(lo))
            self.solver.constraints_set(s, "uh", np.concatenate(hi))
            self.solver.constraints_set(s, "lbu", self.lower)
            self.solver.constraints_set(s, "ubu", self.upper)
        self.solver.constraints_set(self.stages, "lh", lower_state)
        self.solver.constraints_set(self.stages, "uh", upper_state)

    def _free_stages(self):
        return range(self.stages)

    def _block_parameters(self, p):
        """(stages + 1, npb) from the per-tick (H + 1, NP) parameters of AcadosWholeBodyMPC.plan."""
        S, b = self.stages, self.block
        pb = np.zeros((S + 1, self.npb))
        per = np.zeros((S, b, PER_TICK))
        per[..., :NC] = p[self.tick_index][..., OFFSET["c"]]
        per[..., NC:NC + 3] = p[self.tick_index][..., OFFSET["p_ref"]]
        per[..., NC + 3] = self.active
        pb[:S, :b * PER_TICK] = per.reshape(S, -1)
        pb[S, NC:NC + 3] = p[self.H, OFFSET["p_ref"]]                   # terminal: position reference of x_H
        for name in COMMON:
            pb[:, self.common_slices[name]] = p[0, OFFSET[name]]
        return pb

    def _solve_ocp(self, x0, p, tracking_ref, rows, warm_np, guess, n, relearn):
        H, S, b = self.H, self.stages, self.block
        dt, rate_delay, joint_delay = self.c.dt, self.prober.delay, self.prober.joint_delay
        pinned = np.clip(warm_np[:n], self.lower, self.upper)
        u_guess = warm_np[self.starts].astype(np.float64)
        x_guess = np.empty((S + 1, NX))
        x_guess[0] = simulate(x0, pinned, p, dt, rate_delay, joint_delay)[-1]   # state at the first free tick
        x_guess[1:, :18] = guess[self.later - 1]                                  # the prober's mean states
        x_guess[1:, 18:] = warm_np[self.later - 1]
        self.solver.set(0, "lbx", x_guess[0])
        self.solver.set(0, "ubx", x_guess[0])
        self.solver.set_flat("p", self._block_parameters(p).ravel())
        self.solver.set_flat("u", u_guess.ravel())
        self.solver.set_flat("x", x_guess.ravel())
        yref = np.zeros((S, b * len(tracking_ref[0]) + 9))
        yref[:, :-9] = tracking_ref[rows[self.yref_ticks]].reshape(S, -1)
        for s in range(S):
            self.solver.set(s, "yref", yref[s])
        self.solver.set(S, "yref", tracking_ref[rows[H]])
        setup_done = time.perf_counter()
        status = self.solver.solve()
        for _ in range(self.c.acados_iterations - 1):
            if status not in (0, 2):
                break
            p[:, OFFSET["c"]] = relearn(self._ticks(self.solver.get_flat("u").reshape(S, NU), pinned))
            self.solver.set_flat("p", self._block_parameters(p).ravel())
            status = self.solver.solve()
        solved = time.perf_counter()
        plan = self._ticks(self.solver.get_flat("u").reshape(S, NU), pinned)
        states = simulate(x0, plan, p, self.c.dt, self.prober.delay, self.prober.joint_delay)
        stats = {"acados_ms": 1000 * float(self.solver.get_stats("time_tot")),
                 "predicted_cost": float(self.solver.get_cost())}
        timing = {"solver_setup": 1000 * (setup_done - self._solve_started), "ocp_solve": 1000 * (solved - setup_done),
                  "acados_linearization": 1000 * float(self.solver.get_stats("time_lin")),
                  "acados_qp": 1000 * float(self.solver.get_stats("time_qp")),
                  "acados_qp_iterations": int(np.max(self.solver.get_stats("qp_iter")))}
        return int(status), plan, states, stats, timing

    def _ticks(self, blocks, pinned):
        """Per-tick plan (H, 6): the pinned commands, then each stage's command held for its ticks."""
        return np.concatenate((pinned, np.asarray(blocks)[self.block_of_tick]))
