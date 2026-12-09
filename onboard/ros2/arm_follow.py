#!/usr/bin/env python3
"""arm_follow.py -- the arm for the MPC flights: follows /jepa/arm/goal, logs at 100 Hz.

    source /opt/ros/humble/setup.bash && python3 arm_follow.py

Same bus, IDs, calibration, travel windows, start-up freeze and topics as jepa_arm_logger.py (2026-11-11).
Instead of hold/swing it follows the goals of tarot_mpc_flight.py:
  - goals clamped to the planner's arm range (q1 0.26..1.37, q2 -1.20..1.00 rad) and the servo travel windows;
  - goal speed limited to FOLLOW_V_MAX; jump guard MAX_STEP_COUNTS per 10 ms as before;
  - no goal for GOAL_TIMEOUT_S -> holds the last goal;
  - current above CURRENT_TRIP_A for CURRENT_TRIP_S -> stops following and holds (restart to clear).
It owns the Dynamixel bus (shoulder ID 3, elbow ID 1); stop jepa_arm_logger.py first.
Ctrl+C leaves the arm HELD (torque on). Release on the ground with:
    ~/miniconda3/envs/yolo_env/bin/python3 ~/servo_fix_test/bench/freeze_arm.py --release

TOPICS
  sub /jepa/arm/goal     sensor_msgs/JointState  joint_1, joint_2 goal (rad), from tarot_mpc_flight.py
  pub /jepa/arm/state    sensor_msgs/JointState  position rad, velocity rad/s, effort = current A; stamp = bus read
  pub /jepa/arm/raw      sensor_msgs/JointState  raw servo units
  pub /jepa/arm/command  sensor_msgs/JointState  goal actually written (rad), gripper -1
  pub /jepa/arm/info     std_msgs/String (JSON, latched)
"""
import json
import math
import os
import sys
import threading
import time

RATE_HZ          = 100.0
PORT, BAUD       = "/dev/dynamixel", 2000000
ID_SHOULDER, ID_ELBOW = 3, 1
RAD_PER_COUNT    = 2.0 * math.pi / 4096.0
RPM_PER_UNIT     = 0.229
AMP_PER_UNIT     = 0.00269
RAW_WINDOW       = {ID_SHOULDER: (788, 1842), ID_ELBOW: (222, 2957)}   # as jepa_arm_logger.py
Q_LIMITS         = ((0.26, 1.37), (-1.20, 1.00))                     # planner operating range (rad)
FOLLOW_V_MAX     = 2.0       # rad/s, goal speed limit (planner operating limit 2.5)
GOAL_TIMEOUT_S   = 0.3
MAX_STEP_COUNTS  = 40
CURRENT_TRIP_A   = 1.6
CURRENT_TRIP_S   = 0.3
PROFILE_VELOCITY = 0
GRIPPER_COMMAND  = -1.0

ADDR_TORQUE, ADDR_GOAL, ADDR_PROFILE_VEL = 64, 116, 112
ADDR_READ, LEN_READ = 126, 10

TREE = os.path.expanduser("~/servo_fix_test")
SHOULDER_YAML = ["/home/orin_1/armws/src/Drone_Gripper-main/drone_controller/config/arm_calibration.yaml",
                 os.path.join(TREE, "bench", "arm_calibration.yaml")]
ELBOW_JSON = os.path.join(TREE, "bench", "elbow_rel.json")


def load_calibration():
    import yaml
    off1 = dir1 = None
    for p in SHOULDER_YAML:
        if os.path.exists(p):
            j = yaml.safe_load(open(p, encoding="utf-8"))["joints"]["gripper_shoulder"]
            off1, dir1, src1 = float(j["offset_rad"]), int(j["direction"]), p
            break
    if off1 is None:
        sys.exit("no shoulder calibration in %s" % SHOULDER_YAML)
    d = json.load(open(ELBOW_JSON, encoding="utf-8"))
    return dict(off1=off1, dir1=dir1, shoulder_src=src1, slope2_deg=float(d["slope_deg_per_count"]),
                icpt2_deg=float(d["intercept_deg"]), elbow_src=ELBOW_JSON, elbow_note=d.get("note", ""))


def s32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def s16(v):
    return v - (1 << 16) if v >= 1 << 15 else v


class Cal:
    def __init__(self, c):
        self.c = c

    def q(self, r1, r2):
        c = self.c
        q1 = c["dir1"] * ((r1 - 2048) * RAD_PER_COUNT - c["off1"])
        q2 = math.radians(c["slope2_deg"] * r2 + c["icpt2_deg"])
        return q1, q2

    def raw(self, q1, q2):
        c = self.c
        r1 = (c["off1"] + c["dir1"] * q1) / RAD_PER_COUNT + 2048
        r2 = (math.degrees(q2) - c["icpt2_deg"]) / c["slope2_deg"]
        return r1, r2

    def qdot(self, v1, v2):
        w = RPM_PER_UNIT * 2 * math.pi / 60.0
        return self.c["dir1"] * v1 * w, math.copysign(1.0, self.c["slope2_deg"]) * v2 * w


def clamp(x, lo, hi):
    return min(max(x, lo), hi)


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from dynamixel_sdk import PortHandler, PacketHandler, GroupSyncRead, GroupSyncWrite, COMM_SUCCESS

    cal = Cal(load_calibration())
    port = PortHandler(PORT)
    try:
        opened = port.openPort() and port.setBaudRate(BAUD)
    except Exception as e:                                   # noqa: BLE001
        opened = False
        print("  %s: %s" % (type(e).__name__, e))
    if not opened:
        sys.exit("cannot open %s at %d (U2D2 plugged in? jepa_arm_logger.py still running?)" % (PORT, BAUD))
    ph = PacketHandler(2.0)
    for i in (ID_SHOULDER, ID_ELBOW):
        if ph.ping(port, i)[1] != COMM_SUCCESS:
            sys.exit("servo ID %d does not answer" % i)
    sread = GroupSyncRead(port, ph, ADDR_READ, LEN_READ)
    for i in (ID_SHOULDER, ID_ELBOW):
        sread.addParam(i)
    swrite = GroupSyncWrite(port, ph, ADDR_GOAL, 4)

    def read_both():
        t0 = time.time()
        rc = sread.txRxPacket()
        t1 = time.time()
        if rc != COMM_SUCCESS:
            return None
        out = {}
        for i in (ID_SHOULDER, ID_ELBOW):
            if not sread.isAvailable(i, ADDR_READ, LEN_READ):
                return None
            out[i] = (s32(sread.getData(i, 132, 4)), s32(sread.getData(i, 128, 4)), s16(sread.getData(i, 126, 2)))
        return 0.5 * (t0 + t1), t1 - t0, out

    def write_goals(g1, g2):
        swrite.clearParam()
        for i, g in ((ID_SHOULDER, g1), (ID_ELBOW, g2)):
            g = int(round(g))
            swrite.addParam(i, [g & 0xFF, (g >> 8) & 0xFF, (g >> 16) & 0xFF, (g >> 24) & 0xFF])
        return swrite.txPacket() == COMM_SUCCESS

    r = read_both()
    if r is None:
        sys.exit("first sync read failed")
    _, _, d = r
    r1, r2 = d[ID_SHOULDER][0], d[ID_ELBOW][0]
    q1, q2 = cal.q(r1, r2)
    print("\n  LIVE ARM: raw %d / %d  ->  q1 %.3f rad (%.1f deg below horizontal), q2 %.3f rad (%.1f deg vs the upper arm)"
          % (r1, r2, q1, math.degrees(q1), q2, math.degrees(q2)))
    for i, raw in ((ID_SHOULDER, r1), (ID_ELBOW, r2)):
        lo, hi = RAW_WINDOW[i]
        if not lo <= raw <= hi:
            sys.exit("REFUSED: ID %d raw %d outside its travel window %d..%d -- move the arm into range by hand"
                     % (i, raw, lo, hi))
    for k, qq in ((0, q1), (1, q2)):
        lo, hi = Q_LIMITS[k]
        if not lo <= qq <= hi:
            print("  WARNING: q%d %.3f rad is outside the planner's range %.2f..%.2f; the flight script will refuse"
                  % (k + 1, qq, lo, hi))

    hold = (r1, r2)
    for i in (ID_SHOULDER, ID_ELBOW):
        ph.write4ByteTxRx(port, i, ADDR_PROFILE_VEL, PROFILE_VELOCITY)
    write_goals(*hold)
    for i in (ID_SHOULDER, ID_ELBOW):
        ph.write1ByteTxRx(port, i, ADDR_TORQUE, 1)
        te, rc, _ = ph.read1ByteTxRx(port, i, ADDR_TORQUE)
        if rc != COMM_SUCCESS or te != 1:
            sys.exit("ID %d did not take torque (read back %s)" % (i, te))
    print("  FROZEN at raw %d / %d, torque ON, following /jepa/arm/goal at %.0f Hz. Ctrl+C keeps the arm held."
          % (hold[0], hold[1], RATE_HZ))

    rclpy.init()
    node = Node("tarot_arm_follow")
    be = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=50)
    pub_state = node.create_publisher(JointState, "/jepa/arm/state", be)
    pub_raw = node.create_publisher(JointState, "/jepa/arm/raw", be)
    pub_cmd = node.create_publisher(JointState, "/jepa/arm/command", be)
    latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
    pub_info = node.create_publisher(String, "/jepa/arm/info", latched)
    info = dict(convention="q1 = upper arm below horizontal (0 forward, + down); q2 = forearm relative to upper arm "
                           "(0 in line, + down)", calibration=cal.c, ids=dict(shoulder=ID_SHOULDER, elbow=ID_ELBOW),
                hold_raw=list(hold), hold_q=list(cal.q(*hold)), mode="follow /jepa/arm/goal", q_limits=Q_LIMITS,
                follow_v_max=FOLLOW_V_MAX, goal_timeout_s=GOAL_TIMEOUT_S, gripper_command=GRIPPER_COMMAND,
                rate_hz=RATE_HZ, current_a_per_unit=AMP_PER_UNIT, velocity_rpm_per_unit=RPM_PER_UNIT)
    pub_info.publish(String(data=json.dumps(info)))

    lock = threading.Lock()
    target = dict(q=list(cal.q(*hold)), stamp=None)

    def on_goal(m):
        if len(m.position) < 2 or not all(math.isfinite(x) for x in m.position[:2]):
            return
        with lock:
            target["q"] = [clamp(m.position[0], *Q_LIMITS[0]), clamp(m.position[1], *Q_LIMITS[1])]
            target["stamp"] = time.monotonic()
    # Only the newest goal matters, and the loop below takes one callback per 100 Hz cycle (spin_once). With the
    # depth-50 queue of the other topics, any slow cycle let goals pile up and never drain: in the 2026-11-24 real
    # flight every planner goal was written 0.5 s (50 messages) late. Depth 1 keeps at most one goal waiting.
    newest = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
    node.create_subscription(JointState, "/jepa/arm/goal", on_goal, newest)

    period = 1.0 / RATE_HZ
    goal_q = list(cal.q(*hold))
    goal = [float(hold[0]), float(hold[1])]
    over_since, tripped, timed_out = None, False, True
    n, misses, worst_read, t_report = 0, 0, 0.0, time.monotonic()
    names = ["joint_1", "joint_2"]
    next_t = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)
            now = time.monotonic()
            with lock:
                want_q, stamp = list(target["q"]), target["stamp"]
            fresh = stamp is not None and now - stamp < GOAL_TIMEOUT_S
            if fresh != (not timed_out):
                timed_out = not fresh
                print("  goals %s" % ("arriving: following" if fresh else "stopped: holding the last goal"))
            if fresh and not tripped:
                step = FOLLOW_V_MAX * period
                goal_q = [goal_q[k] + clamp(want_q[k] - goal_q[k], -step, step) for k in (0, 1)]
            want = cal.raw(*goal_q)
            want = (clamp(want[0], *RAW_WINDOW[ID_SHOULDER]), clamp(want[1], *RAW_WINDOW[ID_ELBOW]))
            for k in (0, 1):
                goal[k] += clamp(want[k] - goal[k], -MAX_STEP_COUNTS, MAX_STEP_COUNTS)
            t_cmd = time.time()
            write_goals(goal[0], goal[1])
            gq = cal.q(goal[0], goal[1])
            m = JointState()
            m.header.stamp.sec, m.header.stamp.nanosec = int(t_cmd), int((t_cmd % 1) * 1e9)
            m.name = names + ["gripper"]
            m.position = [gq[0], gq[1], GRIPPER_COMMAND]
            pub_cmd.publish(m)
            r = read_both()
            if r is None:
                misses += 1
            else:
                t_read, dur, d = r
                worst_read = max(worst_read, dur)
                (p1, v1, c1), (p2, v2, c2) = d[ID_SHOULDER], d[ID_ELBOW]
                q1, q2 = cal.q(p1, p2)
                w1, w2 = cal.qdot(v1, v2)
                st = JointState()
                st.header.stamp.sec, st.header.stamp.nanosec = int(t_read), int((t_read % 1) * 1e9)
                st.name = names
                st.position, st.velocity, st.effort = [q1, q2], [w1, w2], [c1 * AMP_PER_UNIT, c2 * AMP_PER_UNIT]
                pub_state.publish(st)
                rw = JointState()
                rw.header = st.header
                rw.name = names
                rw.position, rw.velocity, rw.effort = [float(p1), float(p2)], [float(v1), float(v2)], [float(c1), float(c2)]
                pub_raw.publish(rw)
                amps = max(abs(c1), abs(c2)) * AMP_PER_UNIT
                if amps > CURRENT_TRIP_A:
                    over_since = over_since or now
                    if now - over_since > CURRENT_TRIP_S and not tripped:
                        tripped = True
                        print("  !! current %.2f A > %.1f A for %.1f s: following STOPPED, holding (restart to clear)"
                              % (amps, CURRENT_TRIP_A, CURRENT_TRIP_S))
                else:
                    over_since = None
            n += 1
            if now - t_report >= 5.0:
                print("  %d cycles | read misses %d | worst read %.1f ms | goal q %.3f %.3f | %s"
                      % (n, misses, 1e3 * worst_read, goal_q[0], goal_q[1],
                         "TRIPPED" if tripped else ("following" if fresh else "holding")))
                t_report = now
            next_t += period
            sl = next_t - time.monotonic()
            if sl > 0:
                time.sleep(sl)
            else:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            write_goals(*[int(round(g)) for g in goal])
        except Exception:                                    # noqa: BLE001
            pass
        print("\n  stopped. ARM IS STILL HELD (torque on). On the ground release it with:\n"
              "    ~/miniconda3/envs/yolo_env/bin/python3 ~/servo_fix_test/bench/freeze_arm.py --release")
        port.closePort()
        try:
            node.destroy_node(); rclpy.shutdown()
        except Exception:                                    # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
