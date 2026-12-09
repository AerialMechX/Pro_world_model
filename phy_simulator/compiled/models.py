'The reference model classes with their methods running on the kernels.'

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..config.system import SystemParameters
from ..math3d import FloatArray
from ..models.contacts import (
    ContactReport,
    EndEffectorGroundContact,
    PayloadGroundContact,
    VehicleGroundContact,
)
from ..models.gripper import GraspGateReport, GraspModel, GraspTransform, GripperActuator
from ..models.kinematics import ArmKinematics, FrameKinematics, PointKinematics
from ..models.multibody import (
    AttachmentImpulseResult,
    CoupledDynamics,
    DynamicsResult,
    EndEffectorKinematics,
    RigidBody,
)
from ..models.propulsion import ElectricalState, PropulsionModel, RotorWrench
from ..models.servo import ServoBus, ServoModel, ServoOutput
from ..state import AerialManipulatorState
from . import layout as L
from .errors import raise_for
from .kernels import contacts as kc
from .kernels import gripper as kg
from .kernels import kinematics as kk
from .kernels import multibody as km
from .kernels import propulsion as kp
from .kernels import servo as ks
from .kernels import blas as kb
from .kernels.blas import make_native_scratch
from .pack import pack_arm, pack_parameters, state_to_vector, state_from_vector

__all__ = [
    "CompiledArmKinematics", "CompiledCoupledDynamics", "CompiledEndEffectorGroundContact",
    "CompiledGraspModel", "CompiledGripperActuator", "CompiledPayloadGroundContact",
    "CompiledPropulsionModel", "CompiledServoBus", "CompiledServoModel", "CompiledVehicleGroundContact",
    "compiled_models", "reference_models",
]

def _t3(value) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    return (float(array[0]), float(array[1]), float(array[2]))

def _t4(value) -> tuple[float, float, float, float]:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    return (float(array[0]), float(array[1]), float(array[2]), float(array[3]))

def _t9(value) -> tuple:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    return tuple(float(item) for item in array[:9])

def _a(value) -> FloatArray:
    return np.array(value, dtype=np.float64)

def _m3(value) -> FloatArray:
    return np.array(value, dtype=np.float64).reshape(3, 3)

def _columns(j0, j1) -> FloatArray:
    return np.column_stack((np.array(j0, dtype=np.float64), np.array(j1, dtype=np.float64)))

def _arm_arrays(arm) -> tuple[np.ndarray, np.ndarray]:
    p = np.zeros(L.P_SIZE)
    pi = np.zeros(L.PI_SIZE, dtype=np.int64)
    pack_arm(arm, p, pi)
    return p, pi

class CompiledArmKinematics(ArmKinematics):
    """``ArmKinematics`` on :mod:`.kernels.kinematics`."""

    def __init__(self, arm, joint_position, joint_velocity) -> None:
        self._p, _ = _arm_arrays(arm)
        q = np.asarray(joint_position, dtype=np.float64)
        qd = np.asarray(joint_velocity, dtype=np.float64)
        self._kin = np.zeros(L.K_SIZE)
        kk.arm_kinematics(self._p, make_native_scratch(), float(q[0]), float(q[1]), float(qd[0]), float(qd[1]),
                          self._kin)
        kin = self._kin
        self.joint_velocity = qd
        self.rotations = (_m3(kin[L.K_R1:L.K_R1 + 9]), _m3(kin[L.K_R2:L.K_R2 + 9]))
        self.origins = (_a(kin[L.K_O1:L.K_O1 + 3]), _a(kin[L.K_O2:L.K_O2 + 3]))
        self.axes = (_a(kin[L.K_A1:L.K_A1 + 3]), _a(kin[L.K_A2:L.K_A2 + 3]))
        self.axis_rates = (_a(kin[L.K_AR1:L.K_AR1 + 3]), _a(kin[L.K_AR2:L.K_AR2 + 3]))
        self.origin_rates = (_a(kin[L.K_OR1:L.K_OR1 + 3]), _a(kin[L.K_OR2:L.K_OR2 + 3]))
        self.end_effector_position = _a(self._p[L.P_EE_POS:L.P_EE_POS + 3])
        self.end_effector_rotation = _m3(self._p[L.P_EE_ROT:L.P_EE_ROT + 9])

    def point_position(self, link: int, local: FloatArray) -> FloatArray:
        return _a(kk.point_position(self._kin, int(link), _t3(local)))

    def point(self, link: int, local: FloatArray) -> PointKinematics:
        position, j0, j1, velocity, bias = kk.point(self._kin, int(link), _t3(local))
        return PointKinematics(_a(position), _columns(j0, j1), _a(velocity), _a(bias))

    def frame(self, link: int, relative_rotation: FloatArray | None = None) -> FrameKinematics:
        if relative_rotation is None:
            rotation, a0, a1, bias = kk.frame(self._kin, int(link))
        else:
            rotation, a0, a1, bias = kk.frame_rotated(self._kin, int(link), _t9(relative_rotation))
        return FrameKinematics(_m3(rotation), _columns(a0, a1), _a(bias))

    def end_effector_point(self, offset: FloatArray | None = None) -> PointKinematics:
        if offset is None:
            position, j0, j1, velocity, bias = kk.end_effector_point(self._p, self._kin)
        else:
            position, j0, j1, velocity, bias = kk.end_effector_point_offset(self._p, self._kin, _t3(offset))
        return PointKinematics(_a(position), _columns(j0, j1), _a(velocity), _a(bias))

    def end_effector_frame(self, relative_rotation: FloatArray | None = None) -> FrameKinematics:
        if relative_rotation is None:
            rotation, a0, a1, bias = kk.end_effector_frame(self._p, self._kin)
        else:
            rotation, a0, a1, bias = kk.end_effector_frame_rotated(self._p, self._kin, _t9(relative_rotation))
        return FrameKinematics(_m3(rotation), _columns(a0, a1), _a(bias))

class CompiledPropulsionModel(PropulsionModel):
    """``PropulsionModel`` on :mod:`.kernels.propulsion`."""

    def __init__(self, parameters: SystemParameters) -> None:
        super().__init__(parameters)
        self._p, self._pi = pack_parameters(parameters)
        self._nat = make_native_scratch()

    def duty_from_throttle(self, throttle: FloatArray) -> FloatArray:
        return _a(kp.duty_from_throttle(self._p, _t4(throttle)))

    def electrical(self, duty: FloatArray, rotor_speed: FloatArray) -> ElectricalState:
        res = np.zeros(L.R_SIZE)
        kp.electrical(self._p, self._pi, self._nat, _t4(duty), _t4(rotor_speed), res)
        return ElectricalState(_a(res[L.R_DUTY:L.R_DUTY + 4]), float(res[L.R_BUS_VOLTAGE]),
                               _a(res[L.R_MOTOR_CURRENT:L.R_MOTOR_CURRENT + 4]), float(res[L.R_BATTERY_CURRENT]),
                               _a(res[L.R_SHAFT:L.R_SHAFT + 4]))

    def rotor_acceleration(self, electrical: ElectricalState, rotor_speed: FloatArray) -> FloatArray:
        res = np.zeros(L.R_SIZE)
        res[L.R_SHAFT:L.R_SHAFT + 4] = electrical.shaft_torque
        kp.rotor_acceleration(self._p, _t4(rotor_speed), res)
        return _a(res[L.R_ROTOR_ACC:L.R_ROTOR_ACC + 4])

    def ground_effect_gain(self, rotor_heights: FloatArray) -> FloatArray:
        return _a(kp.ground_effect_gain(self._p, self._pi, _t4(rotor_heights)))

    def wrench(self, *, rotor_speed, shaft_torque, angular_velocity_body, air_velocity_body, rotor_heights) -> RotorWrench:
        res = np.zeros(L.R_SIZE)
        res[L.R_SHAFT:L.R_SHAFT + 4] = shaft_torque
        kp.wrench(self._p, self._pi, _t4(rotor_speed), _t3(angular_velocity_body), _t3(air_velocity_body),
                  _t4(rotor_heights), res)
        return RotorWrench(_a(res[L.R_THRUSTS:L.R_THRUSTS + 4]), _a(res[L.R_ROTOR_FORCE:L.R_ROTOR_FORCE + 3]),
                           _a(res[L.R_ROTOR_TORQUE:L.R_ROTOR_TORQUE + 3]), _a(res[L.R_GAIN:L.R_GAIN + 4]))

    def speed_for_thrust(self, thrust: FloatArray) -> FloatArray:
        return _a(kp.speed_for_thrust(self._p, _t4(thrust)))

    def throttle_for_speed(self, speed: FloatArray, bus_voltage: float) -> FloatArray:
        return _a(kp.throttle_for_speed(self._p, self._nat, _t4(speed), float(bus_voltage)))

class CompiledServoModel(ServoModel):
    """``ServoModel`` on :mod:`.kernels.servo`."""

    def __init__(self, arm) -> None:
        super().__init__(arm)
        self._p, self._pi = _arm_arrays(arm)
        self._nat = make_native_scratch()

    def clamp_goal(self, goal: FloatArray) -> FloatArray:
        goal = np.asarray(goal, dtype=np.float64)
        return np.array([ks.clamp_goal_joint(self._p, self._pi, j, float(goal[j])) for j in range(2)])

    def output(self, joint_position, joint_velocity, goal, reference, integral) -> ServoOutput:
        q, qd = np.asarray(joint_position, dtype=np.float64), np.asarray(joint_velocity, dtype=np.float64)
        goal, reference = np.asarray(goal, dtype=np.float64), np.asarray(reference, dtype=np.float64)
        integral = np.asarray(integral, dtype=np.float64)
        smoothed = ks.friction_smoothing(self._p, self._nat, float(qd[0]), float(qd[1]))
        rows = np.array([ks.output_joint(self._p, self._pi, j, float(q[j]), float(qd[j]), float(goal[j]),
                                         float(reference[j]), float(integral[j]), smoothed[j]) for j in range(2)])
        return ServoOutput(rows[:, 0].copy(), rows[:, 1].copy(), rows[:, 2].copy(), rows[:, 3].copy(),
                           rows[:, 4].copy(), rows[:, 5].copy())

    def advance_reference(self, reference, velocity, goal, dt):
        reference, velocity = np.asarray(reference, dtype=np.float64), np.asarray(velocity, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        pairs = [ks.advance_reference_joint(self._p, self._pi, j, float(reference[j]), float(velocity[j]),
                                            float(goal[j]), float(dt)) for j in range(2)]
        return np.array([pair[0] for pair in pairs]), np.array([pair[1] for pair in pairs])

    def advance_integral(self, integral, reference, joint_position, dt):
        integral, reference = np.asarray(integral, dtype=np.float64), np.asarray(reference, dtype=np.float64)
        q = np.asarray(joint_position, dtype=np.float64)
        return np.array([ks.advance_integral_joint(self._p, self._pi, j, float(integral[j]), float(reference[j]),
                                                   float(q[j]), float(dt)) for j in range(2)])

class CompiledServoBus(ServoBus):
    """``ServoBus`` on :mod:`.kernels.servo`."""

    def __init__(self, arm) -> None:
        super().__init__(arm)
        self._p, _ = _arm_arrays(arm)
        self._aux = np.zeros(L.A_SIZE)
        self._iaux = np.zeros(L.IA_SIZE, dtype=np.int64)
        capacity = 4 + max(int(np.ceil(latency / period)) for latency, period in zip(self.latencies, self.periods))
        self._time = np.zeros((2, capacity))
        self._value = np.zeros((2, capacity))

    def reset(self, goal: FloatArray, time: float = 0.0) -> None:
        goal = np.asarray(goal, dtype=np.float64)
        ks.bus_reset(self._aux, self._iaux, float(goal[0]), float(goal[1]), float(time))

    def update(self, requested: FloatArray, time: float) -> FloatArray:
        requested = np.asarray(requested, dtype=np.float64)
        status, goal0, goal1 = ks.bus_update(self._p, self._aux, self._iaux, self._time, self._value,
                                             float(requested[0]), float(requested[1]), float(time))
        raise_for(status)
        return np.array([goal0, goal1])

class CompiledVehicleGroundContact(VehicleGroundContact):
    """``VehicleGroundContact`` on :mod:`.kernels.contacts`."""

    def __init__(self, parameters: SystemParameters) -> None:
        super().__init__(parameters)
        self._p, self._pi = pack_parameters(parameters)

    def generalized_force(self, *, position_world, rotation, linear_velocity_world, angular_velocity_body):
        out = np.zeros(8)
        active, penetration, normal = kc.vehicle_generalized_force(
            self._p, self._pi, _t3(position_world), _t9(rotation), _t3(linear_velocity_world),
            _t3(angular_velocity_body), out)
        return out, ContactReport(bool(active), float(penetration), float(normal))

class CompiledEndEffectorGroundContact(EndEffectorGroundContact):
    """``EndEffectorGroundContact`` on :mod:`.kernels.contacts`."""

    def __init__(self, parameters: SystemParameters) -> None:
        super().__init__(parameters)
        self._p, self._pi = pack_parameters(parameters)

    def touching(self, position_world) -> bool:
        return bool(kc.gripper_touching(self._p, self._pi, _t3(position_world)))

    def generalized_force(self, *, position_world, linear_velocity_world, linear_jacobian):
        active, penetration, normal, force = kc.gripper_contact_force(
            self._p, self._pi, _t3(position_world), _t3(linear_velocity_world))
        generalized = np.zeros(8, dtype=np.float64)
        if active:
            product = np.zeros(8)
            kb.matvec_transposed(np.ascontiguousarray(linear_jacobian, dtype=np.float64), 3, 8,
                                 np.asarray(force, dtype=np.float64), product)
            generalized += product
        return generalized, ContactReport(bool(active), float(penetration), float(normal))

class CompiledPayloadGroundContact(PayloadGroundContact):
    """``PayloadGroundContact`` on :mod:`.kernels.contacts`."""

    def __init__(self, parameters: SystemParameters) -> None:
        super().__init__(parameters)
        self._p, self._pi = pack_parameters(parameters)
        self._contacts = np.zeros((17, 16))
        self._nat = make_native_scratch()

    def resolve(self, *, position_world, quaternion_wxyz, linear_velocity_world, angular_velocity_world):
        s = np.zeros(L.S_SIZE)
        s[L.S_PL_POS:L.S_PL_POS + 3] = position_world
        s[L.S_PL_QUAT:L.S_PL_QUAT + 4] = quaternion_wxyz
        s[L.S_PL_VEL:L.S_PL_VEL + 3] = linear_velocity_world
        s[L.S_PL_OMEGA:L.S_PL_OMEGA + 3] = angular_velocity_world
        status = kc.payload_resolve(self._p, self._pi, self._nat, s, self._contacts)
        raise_for(status)
        return (_a(s[L.S_PL_POS:L.S_PL_POS + 3]), _a(s[L.S_PL_VEL:L.S_PL_VEL + 3]),
                _a(s[L.S_PL_OMEGA:L.S_PL_OMEGA + 3]), bool(s[L.S_PL_GROUND] != 0.0))

class CompiledGripperActuator(GripperActuator):
    """``GripperActuator`` on :mod:`.kernels.gripper`."""

    def __init__(self, parameters: SystemParameters) -> None:
        super().__init__(parameters)
        self._p, _ = pack_parameters(parameters)

    def target(self, command: float, current_target: float) -> float:
        return float(kg.actuator_target(self._p, float(command), float(current_target)))

    def step(self, opening, velocity, target, dt):
        opening, velocity, acceleration = kg.actuator_step(self._p, float(opening), float(velocity),
                                                           float(target), float(dt))
        return float(opening), float(velocity), float(acceleration)

class CompiledGraspModel(GraspModel):
    """``GraspModel`` on :mod:`.kernels.gripper`."""

    def __init__(self, parameters: SystemParameters) -> None:
        super().__init__(parameters)
        self._p, self._pi = pack_parameters(parameters)
        self._nat = make_native_scratch()

    def gates(self, state, end_effector_position, end_effector_quaternion, end_effector_linear_velocity):
        s = state_to_vector(state)
        status, satisfied, distance, speed, orientation = kg.gates(
            self._p, self._pi, self._nat, s, _t3(end_effector_position), _t4(end_effector_quaternion),
            _t3(end_effector_linear_velocity))
        raise_for(status)
        return GraspGateReport(bool(satisfied), float(distance), float(speed), float(orientation),
                               float(state.gripper_opening))

    def object_width(self, state, effector_quaternion) -> float:
        return float(kg.object_width(self._p, self._pi, state_to_vector(state), _t4(effector_quaternion)))

    def capture_transform(self, state, end_effector_position, end_effector_quaternion) -> GraspTransform:
        status, offset, quaternion = kg.capture_transform(state_to_vector(state), _t3(end_effector_position),
                                                          _t4(end_effector_quaternion))
        raise_for(status)
        return GraspTransform(_a(offset), _a(quaternion))

    def payload_pose(self, transform, end_effector_position, end_effector_quaternion):
        status, position, orientation = kg.payload_pose(_t3(transform.offset_ee), _t4(transform.quaternion_ee),
                                                        _t3(end_effector_position), _t4(end_effector_quaternion))
        raise_for(status)
        return _a(position), _a(orientation)

    def holding_wrench(self, state, payload_linear_acceleration, payload_angular_acceleration):
        status, force, torque = kg.holding_wrench(self._p, self._pi, state_to_vector(state),
                                                  _t3(payload_linear_acceleration), _t3(payload_angular_acceleration))
        raise_for(status)
        return float(force), float(torque)

    def slips(self, holding_force: float, holding_torque: float) -> bool:
        return bool(kg.slips(self._p, self._pi, float(holding_force), float(holding_torque)))

class CompiledCoupledDynamics(CoupledDynamics):
    """``CoupledDynamics`` on :mod:`.kernels.multibody`."""

    def __init__(self, parameters: SystemParameters) -> None:
        super().__init__(parameters)
        self.propulsion = CompiledPropulsionModel(parameters)
        self.servos = CompiledServoModel(parameters.arm)
        self.vehicle_contact = CompiledVehicleGroundContact(parameters)
        self.gripper_contact = CompiledEndEffectorGroundContact(parameters)
        self._p, self._pi = pack_parameters(parameters)
        self._ws = km.make_workspace()

    def kinematics(self, state: AerialManipulatorState) -> ArmKinematics:
        joint_velocity = state.joint_velocity if self.parameters.arm.enabled else np.zeros(2)
        return CompiledArmKinematics(self.parameters.arm, state.joint_position, joint_velocity)

    def _body_rows(self, state, include_attached_payload) -> tuple[np.ndarray, int]:
        s = state_to_vector(state)
        kin = self._ws[km.W_KIN]
        km.kinematics(self._p, self._pi, self._ws[km.W_NATIVE], s, kin)
        include = -1 if include_attached_payload is None else int(bool(include_attached_payload))
        rows = np.zeros((L.MAX_BODIES, L.B_SIZE))
        count = km.bodies(self._p, self._pi, s, kin, rows, include)
        return rows, count

    def bodies(self, state, kinematics=None, *, include_attached_payload=None) -> tuple[RigidBody, ...]:
        rows, count = self._body_rows(state, include_attached_payload)
        names = ["airframe"] + [link.name for link in self.parameters.arm.links] + ["gripper", "payload"]
        result = []
        for index in range(count):
            row = rows[index]
            result.append(RigidBody(
                names[index], float(row[L.B_MASS]), _a(row[L.B_COM:L.B_COM + 3]),
                _columns(row[L.B_J0:L.B_J0 + 3], row[L.B_J1:L.B_J1 + 3]), _a(row[L.B_VEL:L.B_VEL + 3]),
                _a(row[L.B_BIAS:L.B_BIAS + 3]), _m3(row[L.B_ROT:L.B_ROT + 9]),
                _columns(row[L.B_A0:L.B_A0 + 3], row[L.B_A1:L.B_A1 + 3]), _a(row[L.B_ABIAS:L.B_ABIAS + 3]),
                _m3(row[L.B_INERTIA:L.B_INERTIA + 9]), float(row[L.B_DRAG])))
        return tuple(result)

    @staticmethod
    def _rows_from_bodies(bodies) -> np.ndarray:
        rows = np.zeros((L.MAX_BODIES, L.B_SIZE))
        for index, body in enumerate(bodies):
            row = rows[index]
            row[L.B_MASS] = body.mass
            row[L.B_COM:L.B_COM + 3] = body.com_body
            row[L.B_J0:L.B_J0 + 3] = np.asarray(body.com_jacobian)[:, 0]
            row[L.B_J1:L.B_J1 + 3] = np.asarray(body.com_jacobian)[:, 1]
            row[L.B_VEL:L.B_VEL + 3] = body.com_velocity
            row[L.B_BIAS:L.B_BIAS + 3] = body.com_bias
            row[L.B_ROT:L.B_ROT + 9] = np.asarray(body.rotation).reshape(-1)
            row[L.B_A0:L.B_A0 + 3] = np.asarray(body.angular_jacobian)[:, 0]
            row[L.B_A1:L.B_A1 + 3] = np.asarray(body.angular_jacobian)[:, 1]
            row[L.B_ABIAS:L.B_ABIAS + 3] = body.angular_bias
            row[L.B_INERTIA:L.B_INERTIA + 9] = np.asarray(body.inertia_body).reshape(-1)
            row[L.B_DRAG] = body.drag_coefficient
        return rows

    def _assemble(self, state, rotation, bodies, air_velocity_world):
        rows = self._rows_from_bodies(bodies)
        s = state_to_vector(state)
        mass_matrix, bias, gravity, drag = np.zeros((8, 8)), np.zeros(8), np.zeros(8), np.zeros(8)
        use_air = air_velocity_world is not None
        air = _t3(air_velocity_world) if use_air else (0.0, 0.0, 0.0)
        km.assemble(self._p, self._pi, s, _t9(rotation), rows, len(bodies), use_air, air,
                    mass_matrix, bias, gravity, drag)
        return mass_matrix, bias, gravity, drag

    def control_terms(self, state):
        km.control_terms(self._p, self._pi, state_to_vector(state), self._ws)
        return self._ws[km.W_MASS].copy(), self._ws[km.W_GRAVITY].copy()

    def evaluate(self, state, duty, *, check_condition: bool = True) -> DynamicsResult:
        s = state_to_vector(state)
        res = np.zeros(L.R_SIZE)
        status = km.evaluate(self._p, self._pi, s, _t4(duty), bool(check_condition), self._ws, res)
        if status != L.OK:
            aux = np.zeros(L.A_SIZE)
            aux[L.A_ERROR_VALUE] = res[L.R_CONDITION]
            raise_for(status, aux)
        mass_matrix, bias, generalized = (self._ws[index].copy() for index in (km.W_MASS, km.W_BIAS, km.W_GENERALIZED))
        servo = None
        if res[L.R_HAS_SERVO] != 0.0:
            servo = ServoOutput(*(_a(res[offset:offset + 2]) for offset in (
                L.R_SERVO_TORQUE, L.R_SERVO_MOTOR, L.R_SERVO_FRICTION, L.R_SERVO_STOP, L.R_SERVO_CURRENT,
                L.R_SERVO_PWM)))
        return DynamicsResult(
            _a(res[L.R_ACC:L.R_ACC + 8]), _a(res[L.R_ROTOR_ACC:L.R_ROTOR_ACC + 4]), mass_matrix, bias, generalized,
            RotorWrench(_a(res[L.R_THRUSTS:L.R_THRUSTS + 4]), _a(res[L.R_ROTOR_FORCE:L.R_ROTOR_FORCE + 3]),
                        _a(res[L.R_ROTOR_TORQUE:L.R_ROTOR_TORQUE + 3]), _a(res[L.R_GAIN:L.R_GAIN + 4])),
            ElectricalState(_a(res[L.R_DUTY:L.R_DUTY + 4]), float(res[L.R_BUS_VOLTAGE]),
                            _a(res[L.R_MOTOR_CURRENT:L.R_MOTOR_CURRENT + 4]), float(res[L.R_BATTERY_CURRENT]),
                            _a(res[L.R_SHAFT:L.R_SHAFT + 4])),
            servo, _a(res[L.R_FORCE_WORLD:L.R_FORCE_WORLD + 3]), _a(res[L.R_TORQUE_BODY:L.R_TORQUE_BODY + 3]),
            float(res[L.R_CONDITION]),
            ContactReport(bool(res[L.R_VEH_ACTIVE]), float(res[L.R_VEH_PENETRATION]), float(res[L.R_VEH_NORMAL])),
            ContactReport(bool(res[L.R_GRIP_ACTIVE]), float(res[L.R_GRIP_PENETRATION]),
                          float(res[L.R_GRIP_NORMAL])),
        )

    @staticmethod
    def _dense(linear_blocks, angular_blocks) -> tuple[FloatArray, FloatArray]:
        negative, rj0, rj1 = linear_blocks
        rotation, ra0, ra1 = angular_blocks
        jv = np.column_stack((np.eye(3), _m3(negative), np.array(rj0), np.array(rj1)))
        jw = np.column_stack((np.zeros((3, 3)), _m3(rotation), np.array(ra0), np.array(ra1)))
        return jv, jw

    def end_effector(self, state, kinematics=None, rotation=None) -> EndEffectorKinematics:
        s = state_to_vector(state)
        status, position, quaternion, linear, angular = km.end_effector(self._p, self._pi, s, self._ws)
        raise_for(status)
        jv, jw = self._dense(*km.end_effector_jacobians(self._p, self._pi, s, self._ws))
        return EndEffectorKinematics(_a(position), _a(quaternion), _a(linear), _a(angular), jv, jw)

    def grasp_point(self, state):
        position, linear_blocks, angular_blocks = km.grasp_point(self._p, self._pi, state_to_vector(state),
                                                                 self._ws)
        jv, jw = self._dense(linear_blocks, angular_blocks)
        return _a(position), jv, jw

    def attached_payload_acceleration(self, state, generalized_acceleration):
        linear, angular = km.attached_payload_acceleration(
            self._p, self._pi, state_to_vector(state), np.asarray(generalized_acceleration, dtype=np.float64),
            self._ws)
        return _a(linear), _a(angular)

    def apply_attachment_impulse(self, state) -> AttachmentImpulseResult:
        if not state.payload_present or state.payload_attached or not self.parameters.payload.enabled:
            raise ValueError("attachment impulse requires a present, detached payload")
        s = state_to_vector(state)
        report = np.zeros(10)
        status = km.apply_attachment_impulse(self._p, self._pi, s, self._ws, report)
        raise_for(status)
        state_from_vector(s, state)
        return AttachmentImpulseResult(float(report[0]), float(report[1]), float(report[2]), float(report[3]),
                                       report[4:10].copy())

def reference_models() -> SimpleNamespace:
    """The reference model classes under the names the model tests use."""
    return SimpleNamespace(
        ArmKinematics=ArmKinematics, CoupledDynamics=CoupledDynamics, PropulsionModel=PropulsionModel,
        ServoModel=ServoModel, ServoBus=ServoBus, VehicleGroundContact=VehicleGroundContact,
        EndEffectorGroundContact=EndEffectorGroundContact, PayloadGroundContact=PayloadGroundContact,
        GripperActuator=GripperActuator, GraspModel=GraspModel)

def compiled_models() -> SimpleNamespace:
    """The kernel-backed model classes under the same names."""
    return SimpleNamespace(
        ArmKinematics=CompiledArmKinematics, CoupledDynamics=CompiledCoupledDynamics,
        PropulsionModel=CompiledPropulsionModel, ServoModel=CompiledServoModel, ServoBus=CompiledServoBus,
        VehicleGroundContact=CompiledVehicleGroundContact, EndEffectorGroundContact=CompiledEndEffectorGroundContact,
        PayloadGroundContact=CompiledPayloadGroundContact, GripperActuator=CompiledGripperActuator,
        GraspModel=CompiledGraspModel)
