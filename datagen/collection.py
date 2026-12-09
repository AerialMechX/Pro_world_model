'Planner-in-the-loop collection for whole-body world-model data.'
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .envelope import FlightEnvelope, load_envelope
from .flight_stack import RateThrustCommand
from .references import FourierSignal, ReferenceSample, random_fourier_signal

ROOT = Path(__file__).resolve().parents[1]
TEACHERS = ("geometric", "nominal_mpc", "sampled_mpc")

BRANCH_KINDS = ("planner_noise", "arm_only", "base_only")

__all__ = ["BRANCH_KINDS", "CollectionConfig", "EpisodeCollection", "TEACHERS", "envelope_scaled_reference",
           "oscillation_rms"]

def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate

@dataclass(frozen=True)
class CollectionConfig:
    mode: str = "teacher"   # "teacher": the original geometric teacher; "planner_mix": this module
    planner_config: str = "configs/mpc.yaml"
    task_config: str = "configs/task.yaml"
    envelope: str = "configs/hardware/envelope.yaml"
    teacher_mix: Mapping[str, float] = field(default_factory=lambda: {
        "geometric": .3, "nominal_mpc": .35, "sampled_mpc": .35})

    sample_probability: float = .6
    sample_temperature: float = 1.
    sampled_planner_config: str | None = None

    base_command_slew: tuple | None = None

    integral_gain: float = 1.5
    integral_limit_m: float = .3
    ee_task_fraction: float = .3
    ee_task_scenarios: tuple = ("hover_free_flight", "independent_arm_motion", "simultaneous_vehicle_arm_motion")
    ee_amplitude_m: tuple = (.15, .15, .12)
    ee_frequency_hz: tuple = (.05, .35)
    ee_max_speed_mps: float = .5
    ee_max_acceleration_mps2: float = 1.5
    arm_probability: float = .75
    arm_amplitude_rad: tuple = (.1, .45)
    arm_frequency_hz: tuple = (.2, 2.)
    arm_step_rate_hz: float = .7
    arm_step_rad: float = .4
    arm_max_speed_radps: float = 1.2

    joint_goal_speed_fraction: float = .6

    reference_envelope_fraction: float = .8
    branch_snapshots: int = 4
    branch_per_snapshot: int = 4
    branch_duration_s: float = .8
    branch_knots: int = 9
    branch_noise_scale: tuple = (.5, 1.5)
    oscillation_band_hz: tuple = (5., 15.)
    oscillation_threshold_radps: float = .2

    def __post_init__(self):
        if self.base_command_slew is not None:
            value = tuple(float(v) for v in self.base_command_slew)
            if len(value) != 4 or not all(math.isfinite(v) and v > 0 for v in value):
                raise ValueError("base_command_slew needs four positive finite limits")
            object.__setattr__(self, "base_command_slew", value)
        if self.mode not in ("teacher", "planner_mix"):
            raise ValueError("collection.mode must be teacher or planner_mix")
        mix = {str(k): float(v) for k, v in dict(self.teacher_mix).items()}
        if set(mix) - set(TEACHERS) or any(v < 0 or not math.isfinite(v) for v in mix.values()) or sum(mix.values()) <= 0:
            raise ValueError(f"collection.teacher_mix needs nonnegative weights for {TEACHERS}")
        object.__setattr__(self, "teacher_mix", mix)
        for name in ("ee_task_scenarios",):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name, size in (("ee_amplitude_m", 3), ("ee_frequency_hz", 2), ("arm_amplitude_rad", 2),
                           ("arm_frequency_hz", 2), ("branch_noise_scale", 2), ("oscillation_band_hz", 2)):
            value = tuple(float(v) for v in getattr(self, name))
            if len(value) != size or not all(math.isfinite(v) and v >= 0 for v in value):
                raise ValueError(f"collection.{name} needs {size} finite nonnegative values")
            object.__setattr__(self, name, value)
        for name in ("sample_probability", "ee_task_fraction", "arm_probability", "reference_envelope_fraction",
                     "joint_goal_speed_fraction"):
            if not 0 <= float(getattr(self, name)) <= 1:
                raise ValueError(f"collection.{name} must lie in [0, 1]")
        for name in ("sample_temperature", "integral_gain", "integral_limit_m", "ee_max_speed_mps",
                     "ee_max_acceleration_mps2", "arm_step_rate_hz", "arm_step_rad", "arm_max_speed_radps",
                     "branch_duration_s", "oscillation_threshold_radps"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"collection.{name} must be finite and nonnegative")
        if min(self.branch_snapshots, self.branch_per_snapshot) < 0 or self.branch_knots < 2:
            raise ValueError("branch counts must be nonnegative and branch_knots at least 2")

    def planner_mix(self) -> bool:
        return self.mode == "planner_mix"

    def load_envelope(self) -> FlightEnvelope:
        return load_envelope(_resolve(self.envelope))

    def serializable(self) -> dict:
        return {**asdict(self), "teacher_mix": dict(self.teacher_mix)}

    def config_digests(self) -> dict:
        """Contents of the files this collection reads, for the run fingerprint."""
        import hashlib
        result = {name: hashlib.sha256(_resolve(path).read_bytes()).hexdigest()
                for name, path in (("planner_config", self.planner_config), ("task_config", self.task_config),
                                   ("envelope", self.envelope), ("mpc_jepa", "mpc.py"),
                                   ("mpc_jepa_policy", "datagen/task_mpc.py"))}
        if self.sampled_planner_config:
            result["sampled_planner_config"] = hashlib.sha256(_resolve(self.sampled_planner_config).read_bytes()).hexdigest()
        return result

def _scaled(signal: FourierSignal, scale: np.ndarray) -> FourierSignal:
    return FourierSignal(signal.offset.copy(), signal.omega.copy(), signal.sin_coeff * scale[:, None],
                         signal.cos_coeff * scale[:, None])

def envelope_scaled_reference(reference, envelope: FlightEnvelope, duration_s: float, fraction: float,
                              goal_speed_fraction: float = 1.):
    'Shrink the band-limited motion of a reference until it fits the operating envelope.'
    o = envelope.operating
    times = np.linspace(0., duration_s, int(round(duration_s * 100)) + 1)
    velocity = np.stack([reference.position_signal.evaluate(t, 1) for t in times])
    acceleration = np.stack([reference.position_signal.evaluate(t, 2) for t in times])
    yaw_rate = np.abs([reference.yaw_signal.evaluate(t, 1)[0] for t in times]).max()
    joint_speed = np.abs(np.stack([reference.joint_signal.evaluate(t, 1) for t in times])).max(0)
    ratio = lambda limit, value: min(1., fraction * limit / value) if value > 1e-9 else 1.
    horizontal = min(ratio(o.max_horizontal_speed_mps, np.linalg.norm(velocity[:, :2], axis=1).max()),
                     ratio(o.max_horizontal_acceleration_mps2, np.linalg.norm(acceleration[:, :2], axis=1).max()))
    vertical = min(ratio(o.max_up_speed_mps, max(velocity[:, 2].max(), 0.)),
                   ratio(o.max_down_speed_mps, max(-velocity[:, 2].min(), 0.)))
    yaw = ratio(o.body_rate_max_radps[2], yaw_rate)
    joints = np.array([ratio(goal_speed_fraction * limit, value)
                       for limit, value in zip(o.joint_speed_max_radps, joint_speed)])
    scale = np.array([horizontal, horizontal, vertical])
    scaled = replace(reference, position_signal=_scaled(reference.position_signal, scale),
                     yaw_signal=_scaled(reference.yaw_signal, np.array([yaw])),
                     joint_signal=_scaled(reference.joint_signal, joints))
    return scaled, {"horizontal": horizontal, "vertical": vertical, "yaw": yaw, "joints": joints.tolist()}

def _sample_with_position(sample: ReferenceSample, position, velocity, acceleration) -> ReferenceSample:
    return replace(sample, position=np.asarray(position, float), velocity=np.asarray(velocity, float),
                   acceleration=np.asarray(acceleration, float))

class ArmExcitation:
    """Joint-goal offsets independent of the vehicle: Fourier motion plus ramped steps."""

    def __init__(self, config: CollectionConfig, rng: np.random.Generator, duration_s: float, dt: float):
        amplitude = rng.uniform(*config.arm_amplitude_rad, size=2)
        self.signal = random_fourier_signal(rng, offset=np.zeros(2), amplitude=amplitude,
                                            frequency_hz=config.arm_frequency_hz, harmonics=6,
                                            max_velocity=np.full(2, .6 * config.arm_max_speed_radps))
        steps = int(round(duration_s / dt)) + 1
        level, levels = np.zeros(2), np.zeros((steps, 2))
        target = np.zeros(2)
        speed = rng.uniform(.5, 1., size=2) * config.arm_max_speed_radps
        rate = config.arm_step_rate_hz * dt
        for k in range(steps):
            if rng.random() < rate:
                target = rng.uniform(-config.arm_step_rad, config.arm_step_rad, size=2)
                speed = rng.uniform(.5, 1., size=2) * config.arm_max_speed_radps
            level = level + np.clip(target - level, -speed * dt, speed * dt)
            levels[k] = level
        offsets = np.stack([self.signal.evaluate(k * dt) for k in range(steps)]) + levels

        limited = offsets.copy()
        bound = config.arm_max_speed_radps * dt
        for k in range(1, steps):
            limited[k] = limited[k - 1] + np.clip(offsets[k] - limited[k - 1], -bound, bound)
        self.offsets, self.dt = limited, dt
        self.amplitude = amplitude

    def offset(self, time_s: float) -> np.ndarray:
        index = min(len(self.offsets) - 1, max(0, int(round(time_s / self.dt))))
        return self.offsets[index]

    def metadata(self) -> dict:
        return {"amplitude_rad": self.amplitude.tolist(), "rms_rad": np.sqrt(np.mean(self.offsets ** 2, 0)).tolist(),
                "max_speed_radps": float(np.abs(np.diff(self.offsets, axis=0)).max() / self.dt)}

def _planner_parts():
    """Import the planner lazily: only planner_mix workers need torch."""
    import torch
    torch.set_num_threads(1)
    from mpc import MPC, load_vehicle, read_config, arm_position
    from datagen.task_mpc import PaperMPC, Task, read_weights, ee_orientation
    return torch, MPC, PaperMPC, Task, load_vehicle, read_config, read_weights, arm_position, ee_orientation

def check_vehicle(sheet: dict, planner_mass: float, nominal) -> None:
    """The planner must describe the plant being collected: same arm geometry and dry mass."""
    arm = nominal.arm
    pairs = (("shoulder_position", arm.joints[0].parent_position), ("elbow_position", arm.joints[1].parent_position),
             ("end_effector_position", arm.end_effector_position))
    for name, value in pairs:
        if not np.allclose(sheet["arm"][name], np.asarray(value, float), atol=1e-6):
            raise ValueError(f"planner vehicle {name} {sheet['arm'][name]} is not the collected arm's "
                             f"{np.asarray(value).tolist()}; give collection.planner_config that vehicle")
    if not math.isclose(planner_mass, float(nominal.dry_mass), rel_tol=5e-3):
        raise ValueError(f"planner mass {planner_mass} kg is not the collected vehicle's {float(nominal.dry_mass):.3f} kg")

class EpisodeCollection:
    """Teacher, arm excitation, end-effector task and branch schedule of one episode."""

    def __init__(self, config: CollectionConfig, envelope: FlightEnvelope, scenario, nominal, seed: int,
                 control_hz: int):
        rng = np.random.default_rng(int(seed) + 7919)
        self.config, self.envelope, self.dt = config, envelope, 1. / control_hz
        names, weights = zip(*config.teacher_mix.items())
        weights = np.asarray(weights, float) / np.sum(weights)
        self.teacher = str(rng.choice(names, p=weights))
        self.rng = np.random.default_rng(rng.integers(2**63))
        self.ee_task = (scenario.name in config.ee_task_scenarios and rng.random() < config.ee_task_fraction)
        self.arm = (ArmExcitation(config, np.random.default_rng(rng.integers(2**63)), scenario.duration_s, self.dt)
                    if rng.random() < config.arm_probability else None)
        self.scenario = scenario
        self.mass = float(nominal.dry_mass)
        self.gravity = float(nominal.simulation.gravity)
        self.planner = None
        self.ee_signal = None
        self.integral = np.zeros(3)
        self.planned = None          # last planned 6-vector (the MPC's own slew reference)
        self.executed = None         # last executed 7-vector
        self.thrust_estimate = None
        self.statistics = {"replans": 0, "sampled_replans": 0, "fallbacks": 0, "solve_ms": []}
        self.command_sources = []
        self.current_source = 0  # geometric, nominal MPC, sampled candidate, fallback
        branch_rng = np.random.default_rng(rng.integers(2**63))
        steps = int(round(config.branch_duration_s * control_hz))
        rows = int(round(scenario.duration_s * control_hz))
        first, last = 50, rows - steps - 1
        self.branch_rows = (sorted(int(r) for r in branch_rng.choice(np.arange(first, last + 1, 10),
                                   size=min(config.branch_snapshots, max(0, (last - first) // 10 + 1)),
                                   replace=False)) if last >= first and config.branch_per_snapshot else [])
        self.branch_rng = branch_rng
        self.branch_steps = steps
        if self.teacher != "geometric" or self.ee_task:
            torch, MPC, PaperMPC, Task, load_vehicle, read_config, read_weights, arm_position, ee_orientation = \
                _planner_parts()
            self.torch, self.Task, self.arm_position, self.ee_orientation = torch, Task, arm_position, ee_orientation
            planner_path = (config.sampled_planner_config if self.teacher == "sampled_mpc" and
                            config.sampled_planner_config else config.planner_config)
            self.planner_config = read_config(_resolve(planner_path))
            self.sheet, _ = load_vehicle(self.planner_config)
            check_vehicle(self.sheet, self.planner_config.mass, nominal)
            self.planner_config.seed = int(rng.integers(2**31))
            if self.teacher != "geometric":
                weights = read_weights(_resolve(config.task_config))
                self.planner = (PaperMPC(self.planner_config, self.sheet, weights=weights) if self.ee_task
                                else MPC(self.planner_config, self.sheet))
            if self.ee_task:
                self._make_ee_signal(rng)

    def _home_offset(self, joints, yaw):
        torch = self.torch
        local = self.arm_position(torch.tensor(np.asarray(joints, np.float32))[None], self.sheet)[0].numpy()
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ local

    def _make_ee_signal(self, rng):
        sample = self.scenario.reference.sample(0.)
        start = sample.position + self._home_offset(sample.joint_position, sample.yaw)
        self.ee_signal = random_fourier_signal(
            rng, offset=start, amplitude=self.config.ee_amplitude_m, frequency_hz=self.config.ee_frequency_hz,
            harmonics=5, max_velocity=np.full(3, self.config.ee_max_speed_mps / math.sqrt(3)),
            max_acceleration=np.full(3, self.config.ee_max_acceleration_mps2 / math.sqrt(3)))

    def ee_target(self, time_s: float):
        return tuple(self.ee_signal.evaluate(time_s, d) for d in (0, 1, 2))

    def geometric_reference(self, sample: ReferenceSample, time_s: float) -> ReferenceSample:
        """For EE tasks the geometric teacher moves the base so the scripted arm reaches the target."""
        if not self.ee_task:
            return sample
        position, velocity, acceleration = self.ee_target(time_s)
        start = self.scenario.reference.sample(0.)
        offset = self._home_offset(sample.joint_position, start.yaw)
        return replace(_sample_with_position(sample, position - offset, velocity, acceleration),
                       yaw=start.yaw, yaw_rate=0.)

    def _state(self, episode):
        feedback = episode.sensors.estimated_state(episode.simulator.state.time, episode.imu_rotation)
        state = np.zeros(18, np.float32)
        state[0:3], state[3:6] = feedback.position_world, feedback.linear_velocity_world
        state[6:10] = feedback.quaternion_wxyz
        state[10:13] = feedback.angular_velocity_body
        state[13:15], state[15:17] = feedback.joint_position, feedback.joint_velocity
        state[17] = self.thrust_estimate
        return state, feedback

    def _preview(self, time_s: float):
        rows = []
        for k in range(self.planner_config.horizon):
            s = self.scenario.reference.sample(time_s + (k + 1) * self.dt)
            rows.append(np.r_[s.position + self.integral, s.velocity, s.acceleration, s.yaw, s.yaw_rate,
                              s.joint_position])
        return np.asarray(rows, np.float32)

    def _task(self, time_s: float):
        'End-effector target plus a weak, fixed preference: hover where the episode started.'
        torch, c = self.torch, self.planner_config
        times = time_s + np.arange(1, c.horizon + 1) * self.dt
        start = self.scenario.reference.sample(0.)
        base = np.zeros((c.horizon, 18), np.float32)
        base[:, 0:3] = start.position
        base[:, 6:10] = [math.cos(start.yaw / 2), 0., 0., math.sin(start.yaw / 2)]
        base[:, 13:15] = start.joint_position
        base[:, 17] = self.mass * self.gravity
        ee = np.zeros((c.horizon, 3), np.float32)
        ee_velocity = np.zeros((c.horizon, 3), np.float32)
        for k, t in enumerate(times):
            position, velocity, _ = self.ee_target(t)
            ee[k], ee_velocity[k] = position, velocity
        base_t = torch.tensor(base)[None]
        return self.Task(base_t, torch.tensor(ee)[None], self.ee_orientation(base_t),
                         torch.tensor(ee_velocity)[None], torch.ones((1, c.horizon)))

    def _choose(self, info):
        """sampled_mpc: execute a softmax-weighted member of the final population."""
        if self.teacher != "sampled_mpc" or self.rng.random() >= self.config.sample_probability:
            return None
        candidates, costs, feasible = self.planner.population
        index = np.flatnonzero(feasible.numpy())
        if len(index) < 2:
            return None
        values = costs.numpy()[index]
        spread = max(float(np.median(values) - values.min()), 1e-9) * self.config.sample_temperature
        weights = np.exp(-(values - values.min()) / spread)
        pick = int(self.rng.choice(index, p=weights / weights.sum()))
        return candidates[pick, 0].numpy().astype(float)

    def command(self, episode, sample: ReferenceSample, geometric: np.ndarray, explored: np.ndarray,
                step: int) -> tuple[np.ndarray, np.ndarray]:
        'Teacher command (baseline) and the executed command, both 7-vectors inside the envelope.'
        time_s = episode.simulator.state.time
        gripper = float(sample.gripper)
        if self.executed is None:
            self.executed = geometric.copy()
            self.planned = geometric[:6].copy()
            self.thrust_estimate = float(geometric[3])
        if self.planner is None:
            baseline = geometric.copy()
            executed = explored.copy()
            self.current_source = 0
        elif step % self.planner_config.replan_steps == 0:
            state, feedback = self._state(episode)
            if not self.ee_task:

                self.integral = np.clip(self.integral + self.config.integral_gain * (sample.position - feedback.position_world)
                                        * self.dt * self.planner_config.replan_steps,
                                        -self.config.integral_limit_m, self.config.integral_limit_m)
            past = np.r_[self.planned, gripper][None].astype(np.float32)
            observations = np.zeros((1, 1), np.float32)
            if self.ee_task:
                chosen, info = self.planner.plan_task(state, observations, past, self._task(time_s))
            else:
                chosen, info = self.planner.plan(state, observations, past, self._preview(time_s))
            self.statistics["replans"] += 1
            if chosen is None:
                self.current_source = 3
                self.statistics["fallbacks"] += 1
                self.planner.reset()
                baseline = geometric.copy()
                executed = explored.copy()
                self.planned = geometric[:6].copy()
            else:
                self.statistics["solve_ms"].append(info["solve_ms"])
                baseline = np.r_[chosen, gripper]
                sampled = self._choose(info)
                self.current_source = 1 if sampled is None else 2
                executed = baseline.copy() if sampled is None else np.r_[sampled, gripper]
                self.statistics["sampled_replans"] += int(sampled is not None)
                self.planned = np.asarray(chosen, float)
            self.held = (baseline.copy(), executed.copy())
        else:
            baseline, executed = (x.copy() for x in self.held)
        baseline[6] = executed[6] = gripper
        if self.arm is not None:
            executed[4:6] = executed[4:6] + self.arm.offset(time_s)
        baseline = self.envelope.bound_command(baseline)
        executed = self.envelope.bound_command(executed, self.executed, self.dt, self.config.joint_goal_speed_fraction)
        if self.config.base_command_slew is not None:
            delta = np.asarray(self.config.base_command_slew) * self.dt
            executed[:4] = np.clip(executed[:4], self.executed[:4] - delta, self.executed[:4] + delta)
        self.executed = executed.copy()
        self.command_sources.append(self.current_source)
        if self.planner is not None:
            decay = math.exp(-self.dt / self.planner_config.thrust_tau)
            self.thrust_estimate = decay * self.thrust_estimate + (1 - decay) * float(executed[3])
        return baseline, executed

    def branch_commands(self, current: np.ndarray) -> list[tuple[int, np.ndarray]]:
        'Alternative command sequences from one snapshot, inside the envelope.'
        c, rng, steps = self.config, self.branch_rng, self.branch_steps
        centre = np.repeat(current[None, :6], steps, 0)
        noise = np.asarray((.28, .28, .16, 2., .03, .03))
        out = []
        for index in range(c.branch_per_snapshot):
            kind = index % len(BRANCH_KINDS)
            scale = rng.uniform(*c.branch_noise_scale)
            knots = rng.standard_normal((c.branch_knots, 6)) * noise * scale
            grid = np.linspace(0, steps - 1, c.branch_knots)
            delta = np.stack([np.interp(np.arange(steps), grid, knots[:, j]) for j in range(6)], 1)
            if BRANCH_KINDS[kind] == "arm_only":
                delta[:, :4] = 0.
                target = rng.uniform(.1, .4, size=2) * np.sign(rng.standard_normal(2))
                speed = rng.uniform(min(1., c.arm_max_speed_radps), c.arm_max_speed_radps)
                ramp = np.clip(np.arange(1, steps + 1)[:, None] * speed * self.dt, 0., np.abs(target)) * np.sign(target)
                delta[:, 4:6] = ramp
            elif BRANCH_KINDS[kind] == "base_only":
                delta[:, 4:6] = 0.
            sequence = np.empty((steps, 7))
            previous = current.copy()
            for k in range(steps):
                previous = self.envelope.bound_command(np.r_[centre[k] + delta[k], current[6]], previous, self.dt,
                                                       c.joint_goal_speed_fraction)
                sequence[k] = previous
            out.append((kind, sequence))
        return out

    def metadata(self) -> dict:
        solve = self.statistics["solve_ms"]
        return {"teacher": self.teacher, "ee_task": self.ee_task,
                "command_source_names": ["geometric", "nominal_mpc", "sampled_candidate", "geometric_fallback"],
                "command_sources": self.command_sources,
                "ee_target_signal": self.ee_signal.serializable() if self.ee_signal is not None else None,
                "arm_excitation": self.arm.metadata() if self.arm is not None else None,
                "replans": self.statistics["replans"], "sampled_replans": self.statistics["sampled_replans"],
                "planner_fallbacks": self.statistics["fallbacks"],
                "planner_solve_ms_p50": float(np.median(solve)) if solve else None,
                "branch_rows": list(self.branch_rows), "branch_steps": self.branch_steps,
                "planner_config": asdict(self.planner_config) if self.planner is not None else None}

def band_rms(signal: np.ndarray, log_hz: float, band_hz: tuple) -> np.ndarray:
    """RMS of each column inside a frequency band."""
    centred = signal - signal.mean(0)
    spectrum = np.fft.rfft(centred, axis=0)
    frequency = np.fft.rfftfreq(len(centred), 1. / log_hz)
    band = (frequency >= band_hz[0]) & (frequency <= band_hz[1])
    return np.sqrt(2. * (np.abs(spectrum[band]) ** 2).sum(0)) / len(centred)

def oscillation_rms(rates: np.ndarray, commands: np.ndarray, log_hz: float, band_hz: tuple) -> np.ndarray:
    'Band-limited body-rate motion beyond what the rate commands contain, per axis.'
    n = min(len(rates), len(commands))
    return np.maximum(0., band_rms(rates[:n], log_hz, band_hz) - band_rms(commands[:n], log_hz, band_hz))

def run_branch(episode, sequence: np.ndarray, rates, limits, check_envelope) -> dict | None:
    """Run one alternative command sequence on a complete copy of the episode."""
    branch = copy.deepcopy(episode)
    states, observations, times = [branch.simulator.full_state_vector()], [branch.observe()], [branch.observation_time]
    actions, outputs, accelerations = [], [], []
    for command in sequence:
        branch.rate_controller.submit(command, branch.simulator.state.time)
        out, acc = [], []
        try:
            for _ in range(rates.physics_per_log):
                info = branch.step(RateThrustCommand(command))
                out.append(info.actuator_output_vector())
                acc.append(info.acceleration_vector())
                check_envelope(branch.simulator, limits)
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError):
            return None
        actions.append(np.asarray(command, float))
        outputs.append(np.mean(out, 0))
        accelerations.append(np.mean(acc, 0))
        states.append(branch.simulator.full_state_vector())
        observations.append(branch.observe())
        times.append(branch.observation_time)
    return {"states": np.stack(states), "observations": np.stack(observations), "observation_time": np.asarray(times),
            "actions": np.stack(actions), "actuator_outputs": np.stack(outputs), "accelerations": np.stack(accelerations)}
