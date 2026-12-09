'Seeded, smooth actuator-command exploration for simulated collection.'
from dataclasses import asdict, dataclass
import numpy as np
from phy_simulator.state import Action
from .references import random_fourier_signal, QuinticTransition

def _pair(value, name: str) -> tuple[float, float]:
    pair = tuple(float(item) for item in value)
    if len(pair) != 2 or not all(np.isfinite(pair)):
        raise ValueError(f'exploration.{name} must be two finite numbers')
    if not 0 <= pair[0] <= pair[1]:
        raise ValueError(f'exploration.{name} must be ordered and non-negative')
    return pair

@dataclass(frozen=True)
class ExplorationConfig:
    enabled: bool = True
    episode_probability: float = 0.8
    strength_range: tuple[float, float] = (0.3, 1.0)
    motor_throttle_amplitude: float = 0.08
    motor_frequency_hz: tuple[float, float] = (1.0, 8.0)
    servo_position_amplitude_rad: float = 0.06
    servo_current_amplitude_a: float = 0.08
    servo_frequency_hz: tuple[float, float] = (0.3, 3.0)
    harmonics: int = 8
    ramp_s: float = 0.5
    event_strength: float = 0.25
    event_margin_s: float = 0.5
    event_ramp_s: float = 0.25

    def __post_init__(self):
        for name in ('strength_range', 'motor_frequency_hz', 'servo_frequency_hz'):
            object.__setattr__(self, name, _pair(getattr(self, name), name))
        for key in ('episode_probability', 'motor_throttle_amplitude', 'servo_position_amplitude_rad',
                    'servo_current_amplitude_a', 'ramp_s', 'event_strength', 'event_margin_s', 'event_ramp_s'):
            value = getattr(self, key)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'exploration.{key} must be finite and non-negative')
        if not 0 <= self.episode_probability <= 1:
            raise ValueError('exploration.episode_probability must be in [0,1]')
        if self.strength_range[1] > 1:
            raise ValueError('exploration.strength_range must lie in [0,1]; raise the amplitudes instead')
        if self.motor_throttle_amplitude > 1:
            raise ValueError('motor_throttle_amplitude must be <= 1')
        if int(self.harmonics) != self.harmonics or self.harmonics < 1:
            raise ValueError('exploration.harmonics must be a positive integer')
        if self.ramp_s <= 0 or self.event_ramp_s <= 0:
            raise ValueError('exploration.ramp_s and event_ramp_s must be positive')
        if self.event_strength > 1:
            raise ValueError('exploration.event_strength must lie in [0,1]')

    def check_rates(self, control_hz: float, servo_bus_hz: float | None = None) -> None:
        """Bands must be representable on the command clock and the servo bus."""
        if max(self.motor_frequency_hz[1], self.servo_frequency_hz[1]) >= .5 * control_hz:
            raise ValueError('exploration frequency must be below half the control rate')
        if servo_bus_hz is not None and self.servo_frequency_hz[1] >= .5 * servo_bus_hz:
            raise ValueError('servo exploration frequency must be below half the servo bus rate')

def gripper_event_windows(event_times, margin_s: float) -> list[tuple[float, float]]:
    """Intervals around scheduled gripper closing and opening, in seconds."""
    windows = []
    if 'gripper_close' in event_times:
        start = min(float(event_times[key]) for key in ('grasp_target', 'gripper_close_start', 'gripper_close')
                    if key in event_times)
        windows.append((start - margin_s, float(event_times['gripper_close']) + margin_s))
    if 'gripper_open' in event_times:
        windows.append((float(event_times['gripper_open']) - margin_s, float(event_times['gripper_open']) + margin_s))
    return windows

class CommandExploration:
    def __init__(self, parameters, config: ExplorationConfig, seed: int, control_hz: int,
                 quiet_windows=(), motor_amplitudes=None):
        config.check_rates(control_hz, min(float(j.servo.bus_rate) for j in parameters.arm.joints))
        self.config = config
        self.parameters = parameters
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.active = bool(config.enabled and rng.random() < config.episode_probability)
        self.strength = float(rng.uniform(*config.strength_range)) if self.active else 0.
        servo = [config.servo_position_amplitude_rad if j.servo.control_mode == 'position'
                 else config.servo_current_amplitude_a for j in parameters.arm.joints]
        self.motor_signal = random_fourier_signal(
            rng, offset=np.zeros(4), amplitude=np.asarray(motor_amplitudes if motor_amplitudes is not None
                else [config.motor_throttle_amplitude] * 4) * self.strength,
            frequency_hz=config.motor_frequency_hz, harmonics=int(config.harmonics))
        self.servo_signal = random_fourier_signal(
            rng, offset=np.zeros(2), amplitude=np.asarray(servo) * self.strength,
            frequency_hz=config.servo_frequency_hz, harmonics=int(config.harmonics))
        self.ramp = QuinticTransition(0, config.ramp_s, 0, 1)
        self.quiet_windows = tuple((float(start), float(end)) for start, end in quiet_windows)
        if any(end < start for start, end in self.quiet_windows):
            raise ValueError('exploration quiet windows must be ordered')

    def envelope(self, time_s: float) -> float:
        """Fraction of the episode strength applied at ``time_s``."""
        ramp = self.config.event_ramp_s
        depth = 0.
        for start, end in self.quiet_windows:
            if time_s < start:
                depth = max(depth, QuinticTransition(start - ramp, start, 0, 1).evaluate(time_s))
            elif time_s <= end:
                depth = 1.
            else:
                depth = max(depth, QuinticTransition(end, end + ramp, 1, 0).evaluate(time_s))
        return 1. - (1. - self.config.event_strength) * depth

    def offset(self, time_s: float) -> np.ndarray:
        scale = self.ramp.evaluate(time_s) * self.envelope(time_s)
        return np.r_[self.motor_signal.evaluate(time_s) * scale, self.servo_signal.evaluate(time_s) * scale, 0.]

    def apply(self, baseline: Action, time_s: float, servos) -> tuple[Action, Action]:

        baseline = Action(baseline.throttle, servos.clamp_goal(baseline.joint_commands), baseline.gripper_command).clipped()
        values = baseline.as_vector() + self.offset(time_s)
        command = Action(values[:4], servos.clamp_goal(values[4:6]), values[6]).clipped()
        return baseline, command

    def metadata(self):
        return {'enabled': self.active, 'seed': self.seed, 'strength': self.strength,
                'settings': asdict(self.config), 'quiet_windows_s': [list(w) for w in self.quiet_windows],
                'motor_signal': self.motor_signal.serializable(), 'servo_signal': self.servo_signal.serializable(),
                'ramp_s': self.config.ramp_s,
                'units': 'motor throttle; servo rad in position mode or A in current mode',
                'recorded_perturbation': 'bounded requested command minus bounded baseline; gripper unchanged'}
