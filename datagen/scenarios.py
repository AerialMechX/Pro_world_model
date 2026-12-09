'Scenario catalogue for closed-loop excitation of the aerial manipulator.'

from __future__ import annotations

from dataclasses import dataclass, replace, field, asdict
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from phy_simulator.models.kinematics import ArmKinematics

from .references import (
    FourierSignal,
    PiecewiseTransition,
    SmoothReference,
    random_fourier_signal,
    periodic_gp_signal,
    reference_identifiers,
)

FloatArray = NDArray[np.float64]

__all__ = ["PROFILES", "SCENARIO_NAMES", "Scenario", "ScenarioProfile", "make_scenario", "scenario_schedule"]

SCENARIO_NAMES: tuple[str, ...] = (
    "hover_free_flight",
    "independent_arm_motion",
    "simultaneous_vehicle_arm_motion",
    "payload_transport",
    "grasping",
    "release",
    "pick_and_place",
    "aggressive_coupled_manoeuvres",
    "table_grasping", "table_pick_and_place",
)

@dataclass(frozen=True)
class ScenarioProfile:
    'One scenario family.'

    position_amplitude: tuple[float, float, float]
    position_frequency_hz: tuple[float, float]
    position_velocity_limit: tuple[float, float, float]
    position_acceleration_limit: tuple[float, float, float]
    yaw_amplitude: float
    yaw_frequency_hz: tuple[float, float]
    joint_offset: tuple[float, float]
    joint_amplitude: tuple[float, float]
    joint_frequency_hz: tuple[float, float]
    joint_velocity_limit: tuple[float, float]
    joint_acceleration_limit: tuple[float, float]
    gripper_waypoints: tuple[tuple[float, float, float], ...]
    payload_present: bool
    payload_attached: bool
    vertical_waypoints: tuple[tuple[float, float, float], ...] | None = None
    grasp_time_fraction: float | None = None
    hover_altitude: tuple[float, float] = (1.6, 2.0)

_OPEN, _CLOSED = -1.0, 1.0

PROFILES: Mapping[str, ScenarioProfile] = {
    "hover_free_flight": ScenarioProfile(
        (0.55, 0.55, 0.25), (0.06, 0.30), (0.8, 0.8, 0.45), (1.6, 1.6, 1.0),
        0.45, (0.05, 0.25), (0.0, 0.0), (0.04, 0.04), (0.05, 0.15),
        (0.15, 0.15), (0.3, 0.3),
        ((0.0, 0.0, _OPEN), (0.4, 0.6, _OPEN)), False, False,
    ),
    "independent_arm_motion": ScenarioProfile(
        (0.02, 0.02, 0.02), (0.05, 0.12), (0.08, 0.08, 0.08), (0.2, 0.2, 0.2),
        0.03, (0.05, 0.10), (0.15, -0.30), (0.65, 0.75), (0.06, 0.38),
        (1.1, 1.2), (2.4, 2.6),
        ((0.0, 0.0, _OPEN), (0.4, 0.6, _OPEN)), False, False,
    ),
    "simultaneous_vehicle_arm_motion": ScenarioProfile(
        (0.65, 0.65, 0.30), (0.06, 0.34), (1.0, 1.0, 0.5), (2.0, 2.0, 1.2),
        0.55, (0.06, 0.32), (0.10, -0.25), (0.55, 0.65), (0.07, 0.40),
        (1.1, 1.2), (2.6, 2.8),
        ((0.0, 0.0, _OPEN), (0.4, 0.6, _OPEN)), False, False,
    ),
    "payload_transport": ScenarioProfile(
        (0.75, 0.75, 0.28), (0.05, 0.24), (0.75, 0.75, 0.35), (1.3, 1.3, 0.75),
        0.35, (0.04, 0.20), (0.25, -0.45), (0.18, 0.20), (0.04, 0.20),
        (0.45, 0.50), (0.9, 1.0),
        ((0.0, 0.0, _CLOSED), (0.4, 0.6, _CLOSED)), True, True,
    ),
    "grasping": ScenarioProfile(
        (0.05, 0.05, 0.0), (0.04, 0.12), (0.12, 0.12, 0.10), (0.3, 0.3, 0.25),
        0.05, (0.04, 0.10), (0.0, 0.0), (0.02, 0.03), (0.04, 0.12),
        (0.15, 0.15), (0.3, 0.3),
        ((0.0, 0.0, _OPEN), (0.45, 0.56, _CLOSED)), True, False,
        vertical_waypoints=((0.0, 0.0, 0.22), (0.16, 0.40, 0.0), (0.64, 0.90, 0.22)),
        grasp_time_fraction=0.50,
        hover_altitude=(0.95, 1.15),
    ),
    "release": ScenarioProfile(
        (0.35, 0.35, 0.15), (0.04, 0.18), (0.40, 0.40, 0.22), (0.75, 0.75, 0.45),
        0.20, (0.04, 0.16), (0.25, -0.50), (0.12, 0.15), (0.04, 0.16),
        (0.35, 0.40), (0.70, 0.80),
        ((0.0, 0.0, _CLOSED), (0.48, 0.62, _OPEN)), True, True,
    ),
    "pick_and_place": ScenarioProfile(
        (0.30, 0.30, 0.0), (0.04, 0.16), (0.35, 0.35, 0.12), (0.7, 0.7, 0.3),
        0.18, (0.04, 0.14), (0.05, -0.15), (0.10, 0.12), (0.04, 0.14),
        (0.30, 0.35), (0.6, 0.7),
        ((0.0, 0.0, _OPEN), (0.26, 0.36, _CLOSED), (0.82, 0.92, _OPEN)),
        True, False,
        vertical_waypoints=(
            (0.0, 0.0, 0.25), (0.08, 0.22, 0.0), (0.42, 0.58, 0.30), (0.66, 0.78, 0.10),
        ),
        grasp_time_fraction=0.31,
        hover_altitude=(0.95, 1.20),
    ),
    "aggressive_coupled_manoeuvres": ScenarioProfile(
        (1.00, 1.00, 0.50), (0.12, 0.62), (1.8, 1.8, 0.9), (4.0, 4.0, 2.3),
        0.85, (0.10, 0.55), (0.10, -0.30), (0.85, 0.95), (0.12, 0.68),
        (1.8, 2.0), (4.4, 4.8),
        ((0.0, 0.0, _CLOSED), (0.4, 0.6, _CLOSED)), True, True,
    ),
}

for _name in ("grasping", "pick_and_place"):
    _profile = PROFILES[_name]
    _place = _name == "pick_and_place"
    PROFILES[_name] = replace(
        _profile, position_amplitude=(0, 0, 0), yaw_amplitude=0,
        joint_offset=(1.10, 0.15), joint_amplitude=(0, 0),
        gripper_waypoints=(((0, 0, _OPEN), (.22, .28, _CLOSED), (.91, .96, _OPEN)) if _place
                           else ((0, 0, _OPEN), (.43, .50, _CLOSED))),
        vertical_waypoints=(((0, 0, .18), (.04, .20, 0), (.35, .50, .22), (.67, .89, .03)) if _place
                            else ((0, 0, .18), (.10, .36, 0), (.65, .90, .22))),
        grasp_time_fraction=.26 if _place else .48,
    )
PROFILES["table_grasping"] = PROFILES["grasping"]
PROFILES["table_pick_and_place"] = PROFILES["pick_and_place"]
PROFILES["hover_free_flight"] = replace(PROFILES["hover_free_flight"],
    joint_amplitude=(0, 0))

@dataclass(frozen=True)
class PickupVariation:
    enabled: bool = True
    bottle_xy_range_m: float = 0.30
    approach_distance_min_m: float = 0.04
    approach_distance_max_m: float = 0.16
    grasp_offset_max_m: float = 0.008
    approach_height_min_m: float = 0.14
    approach_height_max_m: float = 0.22
    approach_duration_min_fraction: float = 0.16
    approach_duration_max_fraction: float = 0.23
    close_jitter_min_fraction: float = -0.02
    close_jitter_max_fraction: float = 0.06

    def __post_init__(self):
        values = asdict(self)
        if any(not np.isfinite(v) for k,v in values.items() if k != 'enabled'):
            raise ValueError('pickup variation values must be finite')
        for low,high in (('approach_distance_min_m','approach_distance_max_m'),
                         ('approach_height_min_m','approach_height_max_m'),
                         ('approach_duration_min_fraction','approach_duration_max_fraction'),
                         ('close_jitter_min_fraction','close_jitter_max_fraction')):
            if getattr(self,low) > getattr(self,high):
                raise ValueError(f'pickup.{low} must be <= {high}')
        if min(self.bottle_xy_range_m,self.approach_distance_min_m,self.grasp_offset_max_m,self.approach_height_min_m) < 0:
            raise ValueError('pickup distances must be non-negative')
        if not 0 < self.approach_duration_min_fraction <= self.approach_duration_max_fraction <= .25:
            raise ValueError('pickup approach duration fractions must be in (0,.25]')
        if not -.05 <= self.close_jitter_min_fraction <= self.close_jitter_max_fraction <= .08:
            raise ValueError('pickup close jitter fractions must be in [-.05,.08]')

@dataclass(frozen=True)
class Scenario:
    name: str
    duration_s: float
    seed: int
    reference: SmoothReference
    initial_position: FloatArray
    initial_joint_position: FloatArray
    payload_present: bool
    payload_attached: bool
    payload_position_hint: FloatArray
    event_times: Mapping[str, float]
    pickup_parameters: Mapping[str, Any] = field(default_factory=dict)

    @property
    def grasp_time_s(self) -> float | None:
        if "grasp_target" in self.event_times:
            return float(self.event_times["grasp_target"])
        fraction = PROFILES[self.name].grasp_time_fraction
        return None if fraction is None else fraction * self.duration_s

    def metadata(self) -> dict[str, Any]:
        return {
            "scenario": self.name,
            "support_surface": "table" if self.name.startswith("table_") else "ground",
            "reference": self.reference.serializable(),
            "duration_s": float(self.duration_s),
            "seed_reference": int(self.seed),
            "reference_group_id": self.reference.group_id,
            "reference_id": self.reference.reference_id,
            "scenario_payload_present": bool(self.payload_present),
            "scenario_payload_attached_initially": bool(self.payload_attached),
            "pickup_parameters": dict(self.pickup_parameters),
            "scenario_event_times": {key: float(value) for key, value in self.event_times.items()},
        }

def _schedule(waypoints: Sequence[tuple[float, float, float]], duration_s: float) -> PiecewiseTransition:
    return PiecewiseTransition.from_waypoints(
        [(start * duration_s, end * duration_s, value) for start, end, value in waypoints]
    )

def _end_effector_offset(model_parameters: Any, joint_position: FloatArray) -> FloatArray:
    """Grasp-centre position in body axes for a joint configuration."""
    kinematics = ArmKinematics(model_parameters.arm, np.asarray(joint_position, dtype=np.float64), np.zeros(2))
    return kinematics.end_effector_point().position

def _grasp_altitude_correction(
    position: FourierSignal,
    joints: FourierSignal,
    vertical: PiecewiseTransition | None,
    target_time: float,
    model_parameters: Any,
) -> FourierSignal:
    'Shift the reference so the end effector meets the payload at ``target_time``.'
    body_z = float(position.evaluate(target_time)[2])
    if vertical is not None:
        body_z += vertical.evaluate(target_time)
    offset = _end_effector_offset(model_parameters, joints.evaluate(target_time))
    corrected = position.offset.copy()
    surface = (float(model_parameters.ground.table_height) if model_parameters.ground.table_enabled
               else float(model_parameters.ground.height))
    corrected[2] += surface + model_parameters.payload.half_height + model_parameters.payload.grasp_position[2] - (body_z + float(offset[2]))
    return FourierSignal(corrected, position.omega, position.sin_coeff, position.cos_coeff)

GROUND_CLEARANCE_M = 0.35

def _clear_of_ground(altitude: tuple[float, float], profile: ScenarioProfile,
                     model_parameters: Any | None) -> tuple[float, float]:
    lowest = 0.0
    if model_parameters is not None:
        lowest = (float(model_parameters.ground.height)
                  + max(0.0, -float(np.min(np.asarray(model_parameters.airframe.landing_contact_points)[:, 2]))))
    low = max(float(altitude[0]), lowest + GROUND_CLEARANCE_M + float(profile.position_amplitude[2]))
    return low, max(low, float(altitude[1]))

def make_scenario(
    name: str,
    *,
    seed: int,
    duration_s: float,
    reference_group: Optional[str] = None,
    model_parameters: Any | None = None,
    pickup: PickupVariation | None = None,
    heading_range_rad: float = 0.0,
    reference_generator: str = "fourier",
    hover_altitude: tuple[float, float] | None = None,
) -> Scenario:
    """``hover_altitude`` replaces the profile's hover-altitude range (pickup scenarios keep their own).
    Its lower end is raised per profile so that the reference, which stays within the profile's vertical
    amplitude of the hover point, keeps the vehicle's lowest contact point ``GROUND_CLEARANCE_M`` off the
    ground."""
    if name not in PROFILES:
        raise ValueError(f"unknown scenario {name!r}; choose from {SCENARIO_NAMES}")
    if duration_s < 1.0:
        raise ValueError("duration_s must be at least 1.0 s")
    if reference_generator not in ("fourier", "periodic_gp"):
        raise ValueError("reference_generator must be fourier or periodic_gp")
    signal_generator = periodic_gp_signal if reference_generator == "periodic_gp" else random_fourier_signal
    profile = PROFILES[name]
    if profile.grasp_time_fraction is not None and duration_s < 8:
        raise ValueError("pickup scenarios need at least 8 seconds for approach, finger closure, and lift")
    if model_parameters is not None:
        model_parameters = model_parameters.copy()
        model_parameters.ground.table_enabled = name.startswith("table_")
    rng = np.random.default_rng(int(seed))
    pickup = pickup or PickupVariation()
    if profile.grasp_time_fraction is not None and pickup.enabled and model_parameters is not None:
        return _random_pickup(name, seed, duration_s, reference_group, model_parameters, pickup, rng)

    altitude_range = (profile.hover_altitude if hover_altitude is None
                      else _clear_of_ground(hover_altitude, profile, model_parameters))
    hover_position = np.asarray([0.0, 0.0, float(rng.uniform(*altitude_range))])
    if name.startswith("table_") and model_parameters is not None:
        hover_position[:2] = model_parameters.ground.table_center
    position = signal_generator(
        rng, offset=hover_position, amplitude=profile.position_amplitude,
        frequency_hz=profile.position_frequency_hz, harmonics=6,
        max_velocity=profile.position_velocity_limit, max_acceleration=profile.position_acceleration_limit,
    )
    aggressive = name == "aggressive_coupled_manoeuvres"

    heading = (float(np.random.default_rng([int(seed), 6007]).uniform(-heading_range_rad, heading_range_rad))
               if heading_range_rad > 0 else 0.0)
    yaw = signal_generator(
        rng, offset=(heading,), amplitude=(profile.yaw_amplitude,), frequency_hz=profile.yaw_frequency_hz,
        harmonics=5, max_velocity=(2.2 if aggressive else 1.2,), max_acceleration=(5.0 if aggressive else 2.5,),
    )
    joint_offset = np.array(profile.joint_offset, dtype=float)
    joint_amplitude = np.array(profile.joint_amplitude, dtype=float)
    if model_parameters is not None:
        arm = model_parameters.arm
        if profile.payload_present or name == "hover_free_flight":
            joint_offset = arm.home_position.copy()
            joint_amplitude = np.minimum(joint_amplitude, [.07, .12])
        else:
            joint_offset = (arm.lower_limits + arm.upper_limits) / 2
        margin = np.minimum(joint_offset - arm.lower_limits, arm.upper_limits - joint_offset)
        joint_amplitude = np.minimum(joint_amplitude, np.maximum(0, margin - .08))
    joints = signal_generator(
        rng, offset=joint_offset, amplitude=joint_amplitude,
        frequency_hz=profile.joint_frequency_hz, harmonics=6,
        max_velocity=profile.joint_velocity_limit, max_acceleration=profile.joint_acceleration_limit,
    )
    gripper = _schedule(profile.gripper_waypoints, duration_s)
    vertical = _schedule(profile.vertical_waypoints, duration_s) if profile.vertical_waypoints else None

    event_times: dict[str, float] = {}
    for segment in gripper.segments:
        if segment.end_value > segment.start_value:
            event_times["gripper_close_start"] = float(segment.start_time)
            event_times["gripper_close"] = float(segment.end_time)
        elif segment.end_value < segment.start_value:
            event_times["gripper_open"] = float(segment.start_time)

    if profile.grasp_time_fraction is not None and model_parameters is not None:
        position = _grasp_altitude_correction(
            position, joints, vertical, profile.grasp_time_fraction * duration_s, model_parameters
        )

    group_id, reference_id = reference_identifiers(name, int(seed), reference_group, (position, yaw, joints))
    reference = SmoothReference(
        position_signal=position, yaw_signal=yaw, joint_signal=joints, gripper_transition=gripper,
        scenario=name, seed=int(seed), group_id=group_id, reference_id=reference_id,
        vertical_transition=vertical,
        horizontal_transition=(_schedule(((0, 0, 0), (.51, .66, .18)), duration_s)
                               if name.endswith("pick_and_place") else None),
    )
    import hashlib, json
    identity = reference.serializable()
    identity.pop("reference_id", None)
    reference = replace(reference, reference_id="ref-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16])
    initial = reference.sample(0.0)

    if profile.grasp_time_fraction is not None:
        grasp = reference.sample(profile.grasp_time_fraction * duration_s)
        resting = float(model_parameters.payload.resting_height) if model_parameters is not None else 0.04
        offset = _end_effector_offset(model_parameters, grasp.joint_position) if model_parameters is not None else np.array([0.,0.,0.])
        c, sn = np.cos(grasp.yaw), np.sin(grasp.yaw)
        rotated = np.array([[c,-sn,0],[sn,c,0],[0,0,1]]) @ offset
        payload_hint = grasp.position + rotated
        if model_parameters is not None:
            payload_hint -= model_parameters.payload.grasp_position
    elif model_parameters is not None:
        payload_hint = initial.position + _end_effector_offset(model_parameters, initial.joint_position)
    else:
        payload_hint = initial.position + np.asarray([0.0, 0.0, -0.45])

    return Scenario(
        name=name, duration_s=float(duration_s), seed=int(seed), reference=reference,
        initial_position=initial.position.copy(), initial_joint_position=initial.joint_position.copy(),
        payload_present=profile.payload_present, payload_attached=profile.payload_attached,
        payload_position_hint=payload_hint, event_times=event_times,
    )

def _random_pickup(name, seed, duration, group, parameters, config, rng):
    table = name.startswith("table_")
    place = name.endswith("pick_and_place")
    centre = np.asarray(parameters.ground.table_center if table else [0.,0.])
    extent = np.full(2, config.bottle_xy_range_m)
    if table:
        available = np.asarray(parameters.ground.table_size) / 2 - parameters.payload.dimensions[:2] / 2 - .06
        if np.any(available <= 0):
            raise ValueError("table is too small for the bottle and contact margin")
        extent = np.minimum(extent, available * .6)
    bottle = np.r_[centre + rng.uniform(-extent, extent),
        (parameters.ground.table_height if table else parameters.ground.height) + parameters.payload.half_height]
    yaw_value = float(rng.uniform(-np.pi,np.pi))
    direction = float(rng.uniform(-np.pi,np.pi))
    distance = float(rng.uniform(config.approach_distance_min_m,config.approach_distance_max_m))
    height = float(rng.uniform(config.approach_height_min_m,config.approach_height_max_m))
    offset_error = rng.uniform(-config.grasp_offset_max_m,config.grasp_offset_max_m,2)
    q = parameters.arm.home_position.copy()
    c,sn = np.cos(yaw_value),np.sin(yaw_value)
    rotation = np.array([[c,-sn,0],[sn,c,0],[0,0,1]])
    body_grasp = bottle + parameters.payload.grasp_position - rotation @ _end_effector_offset(parameters,q)
    body_grasp[:2] += offset_error
    approach = np.r_[distance*np.array([np.cos(direction),np.sin(direction)]),height]
    start = float(rng.uniform(.02,.05))
    arrive = start + float(rng.uniform(config.approach_duration_min_fraction,config.approach_duration_max_fraction))
    close_start = arrive + float(rng.uniform(config.close_jitter_min_fraction,config.close_jitter_max_fraction))
    close_end = close_start + float(rng.uniform(.055,.080))
    lift_start = max(arrive+.14, close_end+.055)
    lift_end = lift_start + .13
    carry_height = float(rng.uniform(.20,.28))
    destination = np.zeros(3)
    if place:
        angle = rng.uniform(-np.pi,np.pi)
        destination[:2] = rng.uniform(.12,.22)*np.array([np.cos(angle),np.sin(angle)])
        if table:
            destination[:2] = np.clip(bottle[:2]+destination[:2],centre-available,centre+available)-bottle[:2]
    waypoints=[(0.,0.,approach),(start,arrive,np.zeros(3)),
               (lift_start,lift_end,np.array([0.,0.,carry_height]))]
    if place:
        transfer_end = lift_end+.12
        waypoints += [(lift_end,transfer_end,destination+np.array([0,0,carry_height])),
                      (transfer_end+.02,.87,destination+np.array([0,0,.035]))]
    transitions=tuple(_schedule([(a,b,float(v[axis])) for a,b,v in waypoints],duration) for axis in range(3))
    grip=[(0,0,_OPEN),(close_start,close_end,_CLOSED)]
    if place:
        open_start=float(rng.uniform(.90,.93));grip += [(open_start,.98,_OPEN)]
    constant=lambda value: FourierSignal(np.asarray(value,dtype=float),np.zeros(1),np.zeros((len(value),1)),np.zeros((len(value),1)))
    position,yaw,joints=constant(body_grasp),constant([yaw_value]),constant(q)
    group_id,identifier=reference_identifiers(name,int(seed),group,(position,yaw,joints))
    reference=SmoothReference(position,yaw,joints,_schedule(grip,duration),name,int(seed),group_id,identifier,
                              position_transitions=transitions)
    import hashlib,json
    identity=reference.serializable();identity.pop('reference_id',None)
    reference=replace(reference,reference_id='ref-'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16])
    events={'grasp_target':arrive*duration,'gripper_close_start':close_start*duration,'gripper_close':close_end*duration,
            'lift_start':lift_start*duration}
    if place: events['gripper_open']=open_start*duration
    details={'settings':asdict(config),'bottle_position_world':bottle.tolist(),'yaw_rad':yaw_value,
             'approach_direction_rad':direction,'approach_offset_world_m':approach.tolist(),
             'grasp_offset_xy_m':offset_error.tolist(),'approach_duration_s':(arrive-start)*duration,
             'peak_reference_approach_speed_mps':1.875*float(np.linalg.norm(approach))/((arrive-start)*duration),
             'placement_offset_world_m':destination.tolist()}
    initial=reference.sample(0)
    return Scenario(name,duration,int(seed),reference,initial.position.copy(),q,True,False,bottle,events,details)

def scenario_schedule(names: Sequence[str], count: int, seed: int) -> list[str]:
    if count < 1:
        raise ValueError("count must be positive")
    selected = tuple(names)
    if not selected or any(name not in PROFILES for name in selected):
        raise ValueError(f"scenario names must be selected from {SCENARIO_NAMES}")
    schedule = [selected[index % len(selected)] for index in range(count)]
    np.random.default_rng(int(seed)).shuffle(schedule)
    return schedule
