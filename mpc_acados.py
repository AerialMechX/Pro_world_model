"Whole-body MPC solved by acados: real-time-iteration SQP on the prober's equations, learned coefficients frozen."
from __future__ import annotations

import ctypes
import hashlib
import inspect
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("ACADOS_SOURCE_DIR", str(Path.home() / "acados"))
NX, NU, NC = 24, 6, 30
PARAMETERS = (("c", NC), ("tau", 3), ("alpha", 1), ("wn", 2), ("zeta", 2), ("j0", 2), ("mass", 1),
              ("joint_lower", 2), ("joint_upper", 2), ("shoulder", 3), ("elbow", 3), ("end_effector", 3),
              ("p_ref", 3), ("dist", 3))
OFFSET, _start = {}, 0
for _name, _size in PARAMETERS:
    OFFSET[_name], _start = slice(_start, _start + _size), _start + _size
NP = _start
NY, NY_E = 22, 13           # residuals: p 3, v 3, heading 2, end effector 3, joints 2 (+ rates 3, slew 6)
SLEW_SCALE = np.array([1., 1., .5, 10., .5, .5])
BIG = 1e6

def _load_libraries():
    """The generated solver links against these; load them globally so no LD_LIBRARY_PATH is needed."""
    lib = Path(os.environ["ACADOS_SOURCE_DIR"]) / "lib"
    for name in ("libblasfeo.so", "libhpipm.so", "libacados.so"):
        ctypes.CDLL(str(lib / name), mode=ctypes.RTLD_GLOBAL)

def _quaternion(ca):
    def qmul(a, b):
        aw, av, bw, bv = a[0], a[1:4], b[0], b[1:4]
        return ca.vertcat(aw * bw - ca.dot(av, bv), aw * bv + bw * av + ca.cross(av, bv))

    def rotate(q, v):
        uv = 2 * ca.cross(q[1:4], v)
        return v + q[0] * uv + ca.cross(q[1:4], uv)

    def qstep(q, rate, dt):
        half = rate * (dt * .5)
        angle = ca.sqrt(ca.sumsqr(half) + 1e-20)
        sinc = ca.if_else(angle < 1e-6, 1 - angle ** 2 / 6, ca.sin(angle) / angle)
        result = qmul(q, ca.vertcat(ca.cos(angle), half * sinc))
        return result / ca.norm_2(result)

    return qmul, rotate, qstep

def symbolic_model(dt: float, rate_delay: int, joint_delay: int):
    """CasADi step x -> x_next of the prober (mpc_jepa.WholeBodyProber.forward) with coefficients as parameters,
    the cost residuals and the constraint expressions."""
    import casadi as ca
    _, rotate, qstep = _quaternion(ca)
    x, u, p = ca.SX.sym("x", NX), ca.SX.sym("u", NU), ca.SX.sym("p", NP)
    par = lambda name: p[OFFSET[name]]
    pos, vel, q, w, j, jd, thrust, held = x[0:3], x[3:6], x[6:10], x[10:13], x[13:15], x[15:17], x[17], x[18:24]
    c = par("c")
    A, r_w, r_f, r_q, k_t = c[0:3], c[15:18], c[24:27], c[27:29], c[29]
    B, C, D = (ca.reshape(c[s:s + 6], 2, 3).T for s in (3, 9, 18))     # row-major (3, 2), as unflatten
    rate_command = held[0:4] if rate_delay else u[0:4]
    joint_command = held[4:6] if joint_delay else u[4:6]
    wn, zeta = par("wn"), par("zeta")
    qdd = wn ** 2 * (joint_command - j) - 2 * zeta * wn * jd + r_q
    next_j = ca.fmin(ca.fmax(j + (jd + qdd * dt) * dt, par("joint_lower")), par("joint_upper"))
    next_jd = (next_j - j) / dt
    error = rate_command[0:3] - w
    next_w = w + (error / par("tau") + A * error + ca.mtimes(B, qdd) + ca.mtimes(C, j - par("j0")) + r_w) * dt
    next_thrust = thrust + (rate_command[3] - thrust) * par("alpha")
    force = ca.vertcat(0, 0, (1 + k_t) * next_thrust / par("mass")) + ca.mtimes(D, qdd) + r_f
    next_q = qstep(q, .5 * (w + next_w), dt)
    midpoint = (q + next_q) / ca.norm_2(q + next_q)

    acceleration = rotate(midpoint, force) + ca.vertcat(0, 0, -9.81) + par("dist")
    x_next = ca.vertcat(pos + vel * dt + .5 * acceleration * dt ** 2, vel + acceleration * dt, next_q, next_w,
                        next_j, next_jd, next_thrust, u)

    def pitch(vector, angle):
        return ca.vertcat(vector[0] * ca.cos(angle) + vector[2] * ca.sin(angle), vector[1],
                          -vector[0] * ca.sin(angle) + vector[2] * ca.cos(angle))

    end_effector = pos + rotate(q, par("shoulder") + pitch(par("elbow"), j[0]) + pitch(par("end_effector"), j[0] + j[1]))
    hx, hy = 1 - 2 * (q[2] ** 2 + q[3] ** 2), 2 * (q[0] * q[3] + q[1] * q[2])
    heading = ca.vertcat(hx, hy) / ca.sqrt(hx ** 2 + hy ** 2 + 1e-9)
    tracking = ca.vertcat(pos, vel, heading, end_effector, j)
    residual = ca.vertcat(tracking, u[0:3], (u - held) / SLEW_SCALE)
    state_limits = ca.vertcat(1 - 2 * (q[1] ** 2 + q[2] ** 2), jd, ca.sumsqr(vel[0:2]), vel[2], w,
                              end_effector[2], ca.sumsqr(pos - par("p_ref")))
    return {"x": x, "u": u, "p": p, "x_next": x_next, "residual": residual, "residual_e": tracking,
            "h": ca.vertcat(u - held, state_limits), "h_e": state_limits}

NH_STATE = 10                 # tilt, joint speed 2, horizontal speed^2, climb, body rate 3, EE height, error^2

def build_solver(horizon: int, dt: float, rate_delay: int, joint_delay: int, directory: Path | None = None):
    import casadi as ca  # noqa: F401
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
    source = inspect.getsource(symbolic_model) + inspect.getsource(build_solver) + repr((NX, NU, NP, NY, PARAMETERS))
    key = hashlib.sha256(f"{source}{horizon}{dt}{rate_delay}{joint_delay}".encode()).hexdigest()[:12]
    directory = Path(directory or ROOT / "runs/acados_build") / key
    sym = symbolic_model(dt, rate_delay, joint_delay)
    model = AcadosModel()
    model.name = f"wholebody_{key}"
    model.x, model.u, model.p = sym["x"], sym["u"], sym["p"]
    model.disc_dyn_expr = sym["x_next"]
    model.cost_y_expr, model.cost_y_expr_e = sym["residual"], sym["residual_e"]

    model.con_h_expr_0, model.con_h_expr, model.con_h_expr_e = sym["h"][:NU], sym["h"], sym["h_e"]
    ocp = AcadosOcp()
    ocp.model = model
    ocp.solver_options.N_horizon = horizon
    ocp.solver_options.tf = horizon * dt
    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.nlp_solver_type = "SQP_RTI"
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_cond_N = max(1, horizon // 4)
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    ocp.solver_options.levenberg_marquardt = 1e-3
    ocp.solver_options.qp_solver_iter_max = 30          # bounds the worst-case solve (one hit 70 ms at 100)
    ocp.solver_options.print_level = 0
    ocp.cost.cost_type, ocp.cost.cost_type_e = "NONLINEAR_LS", "NONLINEAR_LS"
    ocp.cost.W, ocp.cost.W_e = np.eye(NY), np.eye(NY_E)
    ocp.cost.yref, ocp.cost.yref_e = np.zeros(NY), np.zeros(NY_E)
    ocp.parameter_values = np.zeros(NP)
    ocp.constraints.x0 = np.zeros(NX)
    ocp.constraints.idxbu = np.arange(NU)
    ocp.constraints.lbu, ocp.constraints.ubu = -BIG * np.ones(NU), BIG * np.ones(NU)
    nh = NU + NH_STATE
    ocp.constraints.lh_0, ocp.constraints.uh_0 = -BIG * np.ones(NU), BIG * np.ones(NU)
    ocp.constraints.lh, ocp.constraints.uh = -BIG * np.ones(nh), BIG * np.ones(nh)
    ocp.constraints.lh_e, ocp.constraints.uh_e = -BIG * np.ones(NH_STATE), BIG * np.ones(NH_STATE)

    ocp.constraints.idxsh = np.arange(NU, nh)
    ocp.constraints.idxsh_e = np.arange(NH_STATE)
    for suffix, n in (("", NH_STATE), ("_e", NH_STATE)):
        for name, value in (("zl", 1e3), ("zu", 1e3), ("Zl", 1e2), ("Zu", 1e2)):
            setattr(ocp.cost, name + suffix, value * np.ones(n))
    ocp.code_gen_options.code_export_directory = str(directory / "c_generated_code")
    built = (directory / "built").exists()
    directory.mkdir(parents=True, exist_ok=True)
    _load_libraries()
    cwd = os.getcwd()
    try:
        os.chdir(directory)         # acados writes its build files next to the json
        solver = AcadosOcpSolver(ocp, json_file=str(directory / "ocp.json"), generate=not built, build=not built,
                                 verbose=False)
    finally:
        os.chdir(cwd)
    (directory / "built").touch()
    return solver

class AcadosWholeBodyMPC:
    """``plan``/``reset`` of mpc_jepa.MPC, solved by acados on the whole-body prober."""

    def __init__(self, config, sheet: dict, world, prober, device="cpu"):
        from mpc import MPC, WholeBodyDynamics
        if prober.delay > 1 or prober.joint_delay > 1:
            raise ValueError("the acados model carries at most one tick of command delay")
        self.c, self.world, self.prober = config, world, prober
        self.model, self.device = "wholebody", torch.device(device)

        self.helper = MPC(config, sheet, world, device=device, dynamics=WholeBodyDynamics(config, world, prober))
        self.H, self.block, self.pinned = config.horizon, config.replan_steps, config.solve_delay_steps
        arm = sheet["arm"]
        constant = np.zeros(NP)
        for name, value in (("tau", torch.exp(prober.log_rate_tau).mean(0)),
                            ("alpha", 1 - torch.exp(-config.dt / torch.exp(prober.log_thrust_tau)).mean(0)),
                            ("wn", torch.exp(prober.log_joint_frequency).mean(0)),
                            ("zeta", torch.exp(prober.log_joint_damping).mean(0)),
                            ("mass", [config.mass]), ("joint_lower", config.joint_lower), ("joint_upper", config.joint_upper),
                            ("shoulder", arm["shoulder_position"]), ("elbow", arm["elbow_position"]),
                            ("end_effector", arm["end_effector_position"])):
            constant[OFFSET[name]] = torch.as_tensor(value).detach().cpu().numpy() if torch.is_tensor(value) else value
        self.constant = constant
        self._setup_solver()
        self.last_plan, self.predicted_velocity, self.last_time = None, None, None
        self.pending, self.last_request = None, None   # precompute_coefficients: next solve's coefficients
        self.disturbance = np.zeros(3)
        self.accelerometer = [world.names.index(f"accelerometer_{a}") for a in "xyz"]
        self.joint_rate = [world.names.index(f"joint_{j}_velocity") for j in (1, 2)]

        self.learn_device = torch.device(config.learned_device or device)
        self.learn_world, self.learn_prober = world, prober
        if self.learn_device != self.device:
            import copy
            from mpc import WorldContext
            self.learn_world = WorldContext(Path(world.path).parent.parent, config, str(self.learn_device))
            self.learn_prober = copy.deepcopy(prober).to(self.learn_device)
        self._learned = self._coefficients
        self.fast = None
        if config.learned_backend == "numba":                 # fast_learned.py: one compiled CPU function
            from fast_learned import FastLearnedPass
            self.fast = FastLearnedPass(world, prober, self.H)
        self.graph_mode = (config.compile_mode == "cuda_graph" and self.learn_device.type == "cuda"
                           and self.fast is None)
        self._graph = None
        if config.compile_rollout and not self.graph_mode and self.fast is None:
            self.learn_world.compile(config.compile_mode)
            learned = torch.compile(self._coefficients, fullgraph=True, dynamic=False, mode=config.compile_mode)

            self._learned = ((lambda *x: tuple(t.clone() for t in learned(*x)))
                             if config.compile_mode == "reduce-overhead" else learned)

    def _setup_solver(self):
        self.solver = build_solver(self.H, self.c.dt, self.prober.delay, self.prober.joint_delay)
        self._set_weights()
        self._set_bounds()

    def _reset_solver(self):
        self.solver.reset()

    def _solve_ocp(self, x0, p, tracking_ref, rows, warm_np, guess, n, relearn):
        """One solve of the OCP. ``p`` (H+1, NP) stage parameters, ``tracking_ref`` the tracking targets (rows[k]
        for stage k), ``warm_np`` (H, NU) the warm-start commands (the first n pinned), ``guess`` (H, 18) the
        states along them; ``relearn(plan)`` re-evaluates the coefficients along a plan.
        Returns (status: 0 or 2 is a usable plan, plan (H, NU), states (H+1, NX), stats, timing)."""
        H = self.H
        self.solver.set(0, "lbx", x0)
        self.solver.set(0, "ubx", x0)

        self.solver.set_flat("p", p.ravel())
        self.solver.set_flat("u", warm_np.astype(np.float64).ravel())
        self.solver.set_flat("x", np.vstack((x0, np.column_stack((guess, warm_np)))).astype(np.float64).ravel())
        for k in range(H):
            self.solver.set(k, "yref", np.r_[tracking_ref[rows[k]], np.zeros(9)])
        self.solver.set(H, "yref", tracking_ref[rows[H]])
        for k in range(n):
            pin = np.clip(warm_np[k], self.lower, self.upper)
            self.solver.constraints_set(k, "lbu", pin)
            self.solver.constraints_set(k, "ubu", pin)
        setup_done = time.perf_counter()
        status = self.solver.solve()
        for _ in range(self.c.acados_iterations - 1):
            if status not in (0, 2):
                break

            p[:, OFFSET["c"]] = relearn(self.solver.get_flat("u").reshape(H, NU))
            self.solver.set_flat("p", p.ravel())
            status = self.solver.solve()
        solved = time.perf_counter()
        plan = self.solver.get_flat("u").reshape(H, NU)
        states = self.solver.get_flat("x").reshape(H + 1, NX)
        stats = {"acados_ms": 1000 * float(self.solver.get_stats("time_tot")),
                 "predicted_cost": float(self.solver.get_cost())}
        timing = {"solver_setup": 1000 * (setup_done - self._solve_started), "ocp_solve": 1000 * (solved - setup_done),
                  "acados_linearization": 1000 * float(self.solver.get_stats("time_lin")),
                  "acados_qp": 1000 * float(self.solver.get_stats("time_qp")),
                  "acados_qp_iterations": int(np.max(self.solver.get_stats("qp_iter")))}
        return int(status), plan, states, stats, timing

    def _tracking_weights(self):
        """Weights of the 13 tracking residuals (p 3, v 3, heading 2, end effector 3, joints 2); vertical_weight_scale
        on height, climb rate and end-effector height."""
        c = self.c
        w = np.r_[[c.position_weight] * 3, [c.velocity_weight] * 3, [c.yaw_weight] * 2, [c.ee_weight] * 3,
                  [c.joint_weight] * 2]
        w[[2, 5, 10]] *= c.vertical_weight_scale
        return w

    def _slew_weights(self):
        w = np.full(6, float(self.c.slew_weight))
        w[3] *= self.c.thrust_slew_scale
        return w

    def _set_weights(self):
        c, H = self.c, self.H
        tracking = self._tracking_weights()

        stage = np.diag(np.r_[tracking, [c.command_weight] * 3, self._slew_weights()] / H)
        for k in range(H):
            self.solver.cost_set(k, "W", stage)
        self.solver.cost_set(H, "W", np.diag(tracking * (1 / H + c.terminal_weight)))

    def _limits(self):
        """Command bounds, slew per held command, and the state limits (NH_STATE) of every solver."""
        c = self.c
        self.lower = np.r_[[-x for x in c.rate_limit], c.thrust_limits[0], c.joint_lower]
        self.upper = np.r_[list(c.rate_limit), c.thrust_limits[1], c.joint_upper]
        slew = np.asarray(c.command_slew) * c.dt * self.block
        finite = lambda x: min(x, BIG)
        lower_state = np.r_[math.cos(math.radians(c.max_tilt_deg)), [-c.joint_velocity_limit] * 2, -BIG,
                            -finite(c.max_down_speed), [-finite(r) for r in c.state_rate_limit], c.min_ee_height, -BIG]
        upper_state = np.r_[BIG, [c.joint_velocity_limit] * 2, finite(c.max_horizontal_speed) ** 2 if math.isfinite(c.max_horizontal_speed) else BIG,
                            finite(c.max_up_speed), [finite(r) for r in c.state_rate_limit], BIG, c.max_position_error ** 2]
        return slew, lower_state, upper_state

    def _set_bounds(self):
        c = self.c
        slew, lower_state, upper_state = self._limits()
        free = (-BIG * np.ones(NH_STATE), BIG * np.ones(NH_STATE))
        for k in range(self.H):

            lo_s, hi_s = (lower_state, upper_state) if k > c.constraint_grace_steps else free
            if k < self.pinned:
                lo_u, hi_u = -BIG * np.ones(NU), BIG * np.ones(NU)          # pinned to the command still flying
            elif (k - self.pinned) % self.block == 0:
                lo_u, hi_u = -slew, slew                                    # a new held command
            else:
                lo_u = hi_u = np.zeros(NU)                                  # held for the replan period
            self.solver.constraints_set(k, "lh", lo_u if k == 0 else np.r_[lo_u, lo_s])
            self.solver.constraints_set(k, "uh", hi_u if k == 0 else np.r_[hi_u, hi_s])
            if k >= self.pinned:
                self.solver.constraints_set(k, "lbu", self.lower)
                self.solver.constraints_set(k, "ubu", self.upper)
        self.solver.constraints_set(self.H, "lh", lower_state)
        self.solver.constraints_set(self.H, "uh", upper_state)

    def _free_stages(self):
        """Stages whose command bounds are lbu/ubu (acados_block overrides)."""
        return range(self.pinned, self.H)

    def _freeze_joints(self, q):
        """freeze_arm: joint goals of every free stage = q (clipped to the joint limits); set only when q changes."""
        q = np.clip(q, self.lower[4:6], self.upper[4:6])
        if getattr(self, "_frozen", None) is not None and np.array_equal(self._frozen, q):
            return
        lower, upper = self.lower.copy(), self.upper.copy()
        lower[4:6] = upper[4:6] = q
        for k in self._free_stages():
            self.solver.constraints_set(k, "lbu", lower)
            self.solver.constraints_set(k, "ubu", upper)
        self._frozen = q.copy()

    def reset(self):
        self.last_plan = None
        self.pending, self.last_request = None, None
        self._reset_solver()
        self.disturbance = np.zeros(3)
        self.predicted_velocity = None      # (H, 3) world velocity after each command of the last plan
        self.last_time = None

    def _update_disturbance(self, state, observations, used, previous, now):
        """Offset-free tracking: an external-force observer. The measured specific force (accelerometer,
        body frame) minus the prober's specific force at this state, rotated to the world frame and low-pass
        filtered with ``disturbance_tau_s``, is the acceleration the model is missing."""
        tau = self.c.disturbance_tau_s
        if tau <= 0:
            return
        c0, thrust = used[0], float(state[17])
        D, r_f, r_q, k_t = c0[18:24].reshape(3, 2), c0[24:27], c0[27:29], c0[29]
        wn, zeta = self.constant[OFFSET["wn"]], self.constant[OFFSET["zeta"]]
        j, jd = state[13:15], state[15:17]
        if self.c.disturbance_arm_acceleration == "measured" and len(observations) >= 5:
            qdd = (observations[-1, self.joint_rate] - observations[-5, self.joint_rate]) / (4 * self.c.dt)
        else:
            qdd = wn ** 2 * (previous[4:6] - j) - 2 * zeta * wn * jd + r_q
        modelled = np.r_[0., 0., (1 + k_t) * thrust / self.c.mass] + D @ qdd + r_f
        measured = observations[-3:, self.accelerometer].mean(0)
        w, x, y, z = state[6:10]
        rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                             [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                             [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        sample = rotation @ (measured - modelled)
        if self.last_time is None or now is None:
            elapsed = self.block * self.c.dt
        else:
            elapsed = min(max(now - self.last_time, 0.), 1.)
        if self.predicted_velocity is None:                # first plan after a reset: start from the sample
            self.disturbance = sample
        else:
            self.disturbance = self.disturbance + min(1., elapsed / tau) * (sample - self.disturbance)
        self.disturbance = np.clip(self.disturbance, -self.c.disturbance_limit, self.c.disturbance_limit)

    @torch.no_grad()
    def prepare_next(self):
        """precompute_coefficients: the next solve's coefficients, along the plan just solved (call after answering).

        The prober runs from this request's state and latent along the new plan; shifted by one replan period
        it lines up with the next solve's stages, whose warm start is the same plan shifted."""
        if not self.c.precompute_coefficients or self.last_request is None or self.last_plan is None:
            return
        if self.c.compile_rollout and self.c.compile_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        state, obs, past, previous = self.last_request
        used, guess = self.learned_pass(obs, past, state, self.last_plan, previous)
        b = self.block
        shift = lambda x: torch.cat((x[b:], x[-1:].expand(b, -1)))
        self.pending = (shift(used).to(self.device), shift(guess).to(self.device))   # waits for the learned pass

    @torch.no_grad()
    def learned_pass(self, obs, past, state, plan, previous, z0=None):
        """Encoder (unless z0 is given), latent rollout and probers along ``plan``: coefficients (H, 30), states (H, 18).

        On a separate learned_device the outputs stay there; callers convert with .cpu() when they need them."""
        if self.fast is not None:
            arr = lambda x: x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
            used, states = self.fast(arr(obs), arr(past), arr(state), arr(plan), arr(previous))
            return torch.from_numpy(used).to(self.device), torch.from_numpy(states).to(self.device)
        if self.learn_device != self.device:
            obs, past, state, plan, previous = (x.to(self.learn_device) for x in (obs, past, state, plan, previous))
            z0 = None
        if self.graph_mode:
            return self._replay(obs, past, state, plan, previous)
        if z0 is None:
            z0 = self.learn_world.encode(obs[None], past[None])
        return self.coefficients(state, plan, previous, z0)

    def _eager_pass(self, obs, past, state, plan, previous):
        return self._coefficients(state, plan, previous, self.learn_world.encode(obs[None], past[None]))

    def _replay(self, *inputs):
        """compile_mode cuda_graph: the whole eager pass recorded once and replayed (no torch.compile)."""
        if self._graph is None:
            self._static = [x.detach().clone().contiguous() for x in inputs]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._eager_pass(*self._static)
            torch.cuda.current_stream().wait_stream(stream)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._graph_outputs = self._eager_pass(*self._static)
        for destination, source in zip(self._static, inputs):
            destination.copy_(source)
        self._graph.replay()
        return tuple(x.clone() for x in self._graph_outputs)

    @torch.no_grad()
    def coefficients(self, state, plan, previous, z0):
        """Member-mean coefficients (H, 30) of the prober along ``plan`` and its mean predicted states (H, 18)."""
        return self._learned(state, plan, previous, z0)

    def _coefficients(self, state, plan, previous, z0):
        seven = torch.cat((plan, plan.new_full((self.H, 1), -1.)), -1)[None]
        future = self.learn_world.roll(z0, seven)
        states, used = self.learn_prober(state[None], plan[None], previous[None], future,
                                         self.learn_world.normalized_actions(seven)[..., :6], coefficients=True)
        return used.mean(0)[0], states.mean(0)[0]

    @torch.no_grad()
    def plan(self, state, observations, past_actions, reference, now=None):
        """``now``: the caller's clock (s) at this request, for the disturbance estimate; optional."""
        from mpc import P, Q, V, STATE_SIZE, arm_position, rotate
        started = time.perf_counter()
        if self.c.compile_rollout and self.c.compile_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()          # one planning cycle = one CUDA-graph step
        marks = [started]       # stage boundaries for info["timing_ms"]; GPU work is synchronized by .cpu() below

        def mark():
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            marks.append(time.perf_counter())
        precomputed = self.pending if self.c.precompute_coefficients and self.last_plan is not None else None
        self.pending = None
        prepared, refusal = self.helper.prepare(state, observations, past_actions, reference,
                                                encode=precomputed is None and not self.graph_mode and self.fast is None)
        if prepared is None:
            self.last_request = None
            return None, {**refusal, "solver": "acados"}
        mark()
        state, reference, _, previous, z0 = prepared
        if self.c.freeze_arm:
            self._freeze_joints(previous[4:6].cpu().numpy().astype(np.float64))
        H, n = self.H, self.pinned
        warm, reseeded = None, False
        if self.last_plan is not None:

            warm = torch.cat((self.last_plan[self.block:], self.last_plan[-1:].expand(self.block, -1)))

            if not torch.allclose(warm[0], previous, rtol=1e-4, atol=1e-3):
                warm, reseeded = None, True
        if warm is None:
            warm = self.helper.seed_plan(state, reference, previous)
            warm[:n] = previous
        mark()
        past = torch.as_tensor(past_actions, device=self.device, dtype=torch.float32)
        obs = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
        if precomputed is not None and not reseeded:
            used, guess = precomputed       # along this same warm start, from the previous request's latent
        else:
            used, guess = self.learned_pass(obs, past, state, warm, previous, z0)
        used, guess, warm_np = used.cpu().numpy(), guess.cpu().numpy(), warm.cpu().numpy()

        self.last_request = None if reseeded else (state, obs, past, previous)
        mark()
        self._update_disturbance(state.cpu().numpy().astype(np.float64), np.asarray(observations, dtype=np.float64),
                                 used.astype(np.float64), previous.cpu().numpy().astype(np.float64), now)
        self.last_time = now
        ref = reference.cpu().numpy()
        yaw_ref = ref[:, 9]
        target_q = torch.stack((torch.cos(reference[:, 9] / 2), torch.zeros_like(reference[:, 9]),
                                torch.zeros_like(reference[:, 9]), torch.sin(reference[:, 9] / 2)), -1)
        sheet = self.helper.sheet
        target_ee = (reference[:, :3] + rotate(target_q, arm_position(reference[:, 11:13], sheet))).cpu().numpy()
        tracking_ref = np.column_stack((ref[:, :3], ref[:, 3:6], np.cos(yaw_ref), np.sin(yaw_ref), target_ee, ref[:, 11:13]))
        x0 = np.r_[state.cpu().numpy(), previous.cpu().numpy()]
        stages = np.arange(H + 1)
        rows = np.maximum(stages - 1, 0)              # reference[k-1] is the target of x_k, the state after k commands
        p = np.tile(self.constant, (H + 1, 1))
        p[:, OFFSET["c"]] = used[np.minimum(stages, H - 1)]
        p[:, OFFSET["j0"]] = state[13:15].cpu().numpy()
        p[:, OFFSET["p_ref"]] = ref[rows, :3]
        p[:, OFFSET["dist"]] = self.disturbance
        mark()
        self._solve_started = marks[-1]

        def relearn(plan_np):
            iterate = torch.as_tensor(plan_np, dtype=torch.float32, device=self.device)
            return self.learned_pass(obs, past, state, iterate, previous, z0)[0].cpu().numpy()[np.minimum(stages, H - 1)]
        status, plan, all_states, stats, solver_timing = self._solve_ocp(x0, p, tracking_ref, rows, warm_np, guess, n,
                                                                         relearn)
        mark()
        states = all_states[1:, :STATE_SIZE]
        elapsed = (time.perf_counter() - started) * 1000
        stages = ("input_and_encoder", "warm_start", "rollout_and_prober", "conversion", "solve")
        info = {"model": "wholebody", "solver": self.c.solver, "solve_ms": elapsed, "status": status, **stats,
                "reseeded": reseeded,
                "timing_ms": {**{name: 1000 * (b - a) for name, a, b in zip(stages, marks, marks[1:])},
                              **solver_timing}}
        if status not in (0, 2) or not np.isfinite(plan).all():

            self._reset_solver()
            self.predicted_velocity = None
            self.last_request = None
            if self.last_plan is not None:
                fallback = torch.cat((self.last_plan[self.block:], self.last_plan[-1:].expand(self.block, -1)))
                self.last_plan = fallback
                info["reason"] = f"{self.c.solver}_status_{status}_previous_plan"
                return fallback[n].cpu().numpy(), info
            info["reason"] = f"{self.c.solver}_status_{status}"
            return None, info
        self.last_plan = torch.as_tensor(plan, dtype=torch.float32, device=self.device)
        self.predicted_velocity = states[:, V].copy()
        info.update(reason="ok", plan=plan, predicted_states=states, disturbance=self.disturbance.tolist())
        return plan[n].astype(np.float32), info
