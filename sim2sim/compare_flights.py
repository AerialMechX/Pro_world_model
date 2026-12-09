"Compare test flights of the same trajectory: PX4's PID control against the JEPA policy."

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "sim2sim"))

import streams as ev  # noqa: E402

PERIOD = 0.01
PHASES = ("arm_only", "arm_wide", "combined", "agile")
EXTERNAL = ("jepa", "mpc_nominal", "mpc_jepa", "mpc_wholebody")   # flying through PX4's rate loop (test_flight.py)

def _ulog_setpoints(path: Path, rates_flu: np.ndarray, grid: np.ndarray, sheet: dict) -> dict | None:
    "PX4's rate and thrust setpoints on the grid, from the flight log; None without one."
    if not path.exists():
        return None
    from pyulog import ULog

    log = ULog(str(path), ["vehicle_rates_setpoint", "vehicle_angular_velocity"])
    data = {d.name: d.data for d in log.data_list if d.multi_id == 0}
    if "vehicle_rates_setpoint" not in data or "vehicle_angular_velocity" not in data:
        return None
    measured = data["vehicle_angular_velocity"]
    clock = measured["timestamp"] * 1e-6
    roll = measured["xyz[0]"]
    best, offset = -np.inf, 0.0
    for shift in np.arange(-5.0, 5.0, 0.002):
        values = np.interp(grid, clock + shift, roll, left=np.nan, right=np.nan)
        valid = np.isfinite(values)
        if valid.sum() < len(grid) // 2:
            continue
        score = np.corrcoef(values[valid], rates_flu[valid, 0])[0, 1]
        if score > best:
            best, offset = score, shift
    setpoint = data["vehicle_rates_setpoint"]
    times = setpoint["timestamp"] * 1e-6 + offset
    prop = sheet["propulsion"]
    speed = prop["speed_map_min"] + (-setpoint["thrust_body[2]"]) * (prop["speed_map_max"] - prop["speed_map_min"])
    held = lambda values: ev.hold(times, values, grid)

    return {"rates": np.column_stack((held(setpoint["roll"]), -held(setpoint["pitch"]), -held(setpoint["yaw"]))),
            "thrust": held(4.0 * prop["thrust_constant"] * speed ** 2), "clock_offset_s": float(offset),
            "clock_match": float(best)}

def arm_body(joints: np.ndarray, sheet: dict) -> np.ndarray:
    """End-effector origin in body FLU: shoulder + R(q1) elbow + R(q1+q2) end effector (mpc_jepa.arm_position)."""
    q1, q2 = np.asarray(joints).T
    arm = sheet["arm"]
    def pitch(vector, angle):
        x, y, z = vector
        return np.column_stack((x*np.cos(angle)+z*np.sin(angle), np.full(len(angle), y), -x*np.sin(angle)+z*np.cos(angle)))
    return pitch(arm["elbow_position"], q1) + pitch(arm["end_effector_position"], q1+q2) + np.asarray(arm["shoulder_position"])

def load_flight(path: Path, sheet: dict) -> dict:
    data = np.load(path)
    if "reference" not in data.files or len(data["reference"]) == 0:
        raise ValueError(f"{path} has no /jepa/reference stream; record it with the current test_flight.py")
    streams = ev.load_streams(path)
    names = [str(n) for n in streams["phase_name"]]
    times = streams["phase_time"]
    if "arm_only" not in names or "returning" not in names:
        raise ValueError(f"{path}: the flight did not complete its test motions (phases: {names})")
    grid = np.arange(times[names.index("arm_only")], times[names.index("returning")], PERIOD)
    phase = np.full(len(grid), "", dtype=object)
    for index, name in enumerate(names):
        end = times[index + 1] if index + 1 < len(times) else np.inf
        phase[(grid >= times[index]) & (grid < end)] = name
    controller = np.full(len(grid), "px4", dtype=object)
    if "controller_time" in data.files:
        for when, name in zip(data["controller_time"], data["controller_name"]):
            controller[grid >= when] = str(name)

    odo = streams["odometry"]
    pose_time, attitude = odo[:, 0], ev._continuous(odo[:, 4:8])
    rates = 2.0 * ev._multiply(attitude * np.array([1.0, -1.0, -1.0, -1.0]), ev._derivative(pose_time, attitude))[:, 1:]
    q = ev.hold(pose_time, attitude, grid)
    w, x, y, z = q.T
    euler = np.column_stack((np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                             np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
                             np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    reference = data["reference"][np.argsort(data["reference"][:, 0])]
    ref = ev.hold(reference[:, 0], reference[:, 1:], grid)
    rotors = streams["rotors"]
    speed = np.abs(rotors[:, 1:5]) * sheet["rotor_velocity_slowdown"]
    thrust = ev.interval_mean(rotors[:, 0], sheet["propulsion"]["thrust_constant"] * speed ** 2, grid - PERIOD,
                              PERIOD).sum(axis=1)
    flight = {
        "path": path, "grid": grid, "phase": phase, "controller": controller,
        "position": ev.hold(pose_time, odo[:, 1:4], grid),
        "velocity": ev.hold(pose_time, ev._derivative(pose_time, odo[:, 1:4]), grid),
        "euler": euler, "rates": ev.hold(pose_time, rates, grid), "thrust": thrust,
        "reference_position": ref[:, 0:3], "reference_velocity": ref[:, 3:6], "reference_yaw": ref[:, 9],
        "goal": ref[:, 11:13], "joints": ev.hold(streams["joints"][:, 0], streams["joints"][:, 1:3], grid),
        "controller_events": ([(float(t), str(n)) for t, n in zip(data["controller_time"], data["controller_name"])]
                              if "controller_time" in data.files else []),
    }
    reference_q = np.column_stack((np.cos(ref[:, 9]/2), np.zeros((len(ref), 2)), np.sin(ref[:, 9]/2)))
    flight["end_effector"] = flight["position"] + ev.rotate(q, arm_body(flight["joints"], sheet))
    flight["reference_end_effector"] = ref[:, :3] + ev.rotate(reference_q, arm_body(flight["goal"], sheet))
    policy = data["policy_command"] if "policy_command" in data.files else np.zeros((0, 7))
    if len(policy) > 10:
        policy = policy[np.argsort(policy[:, 0])]
        flight["policy_rates"] = ev.hold(policy[:, 0], policy[:, 1:4], grid)
        flight["policy_thrust"] = ev.hold(policy[:, 0], policy[:, 4], grid)
        flight["policy_ms"] = policy[:, 6]

        index = np.searchsorted(policy[:, 0], grid, side="right") - 1
        flight["policy_valid"] = (index >= 0) & (grid - policy[np.clip(index, 0, None), 0] < 0.015)
    flight["px4"] = _ulog_setpoints(path.with_name(path.stem + "_px4.ulg"), flight["rates"], grid, sheet)
    jepa = np.isin(controller, EXTERNAL)
    test = np.isin(phase, PHASES)
    flight["jepa_fraction"] = float((controller[test] == "jepa").mean())
    flight["external_fraction"] = float(jepa[test].mean())
    flight["controller_fractions"] = {name: float((controller[test] == name).mean()) for name in np.unique(controller[test])}

    if flight["px4"] is not None:
        flight["command_rates"] = flight["px4"]["rates"].copy()
        flight["command_thrust"] = flight["px4"]["thrust"].copy()
    else:
        flight["command_rates"], flight["command_thrust"] = np.full((len(grid), 3), np.nan), np.full(len(grid), np.nan)
    if "policy_rates" in flight:
        if flight["px4"] is None:
            flight["command_rates"][jepa] = flight["policy_rates"][jepa]
            flight["command_thrust"][jepa] = flight["policy_thrust"][jepa]
    return flight

def metrics(flight: dict, mask: np.ndarray) -> dict:
    rms = lambda values: float(np.sqrt(np.nanmean(np.square(values)))) if np.any(mask) else math.nan
    error = flight["position"][mask] - flight["reference_position"][mask]
    yaw_error = np.mod(flight["euler"][mask, 2] - flight["reference_yaw"][mask] + np.pi, 2 * np.pi) - np.pi
    tilt = np.degrees(np.arccos(np.clip(np.cos(flight["euler"][mask, 0]) * np.cos(flight["euler"][mask, 1]), -1, 1)))
    rates = flight["command_rates"][mask]
    result = {
        "seconds": float(mask.sum() * PERIOD),
        "position_error_rms_m": rms(np.linalg.norm(error, axis=1)),
        "position_error_max_m": float(np.max(np.linalg.norm(error, axis=1))),
        "end_effector_error_rms_m": rms(np.linalg.norm(flight["end_effector"][mask]-flight["reference_end_effector"][mask], axis=1)),
        "horizontal_error_rms_m": rms(np.linalg.norm(error[:, :2], axis=1)),
        "vertical_error_rms_m": rms(error[:, 2]), "vertical_error_mean_m": float(np.mean(error[:, 2])),
        "velocity_error_rms_mps": rms(np.linalg.norm(flight["velocity"][mask] - flight["reference_velocity"][mask],
                                                     axis=1)),
        "yaw_error_rms_deg": float(np.degrees(rms(yaw_error))),
        "tilt_max_deg": float(tilt.max()),
        "body_rate_rms_radps": rms(np.linalg.norm(flight["rates"][mask], axis=1)),
        "arm_error_rms_rad": [rms(flight["joints"][mask, j] - flight["goal"][mask, j]) for j in range(2)],
        "thrust_std_n": float(np.std(flight["thrust"][mask])),
        "command_rate_step_rms_radps": rms(np.linalg.norm(np.diff(rates, axis=0), axis=1)),
        "command_thrust_step_rms_n": rms(np.diff(flight["command_thrust"][mask])),
        "rate_tracking_rms_radps": rms(np.linalg.norm(rates - flight["rates"][mask], axis=1)),
    }
    if "policy_rates" in flight and flight["px4"] is not None and not np.any(np.isin(flight["controller"][mask], EXTERNAL)):
        valid = mask & flight["policy_valid"]
        if valid.sum() > 10:
            gap = flight["policy_rates"][valid] - flight["px4"]["rates"][valid]
            policy_thrust, px4_thrust = flight["policy_thrust"][valid], flight["px4"]["thrust"][valid]
            result["shadow_vs_px4"] = {
                "rate_difference_rms_radps": [rms(gap[:, i]) for i in range(3)],
                "rate_correlation": [float(np.corrcoef(flight["policy_rates"][valid, i],
                                                       flight["px4"]["rates"][valid, i])[0, 1]) for i in range(3)],
                "thrust_difference_rms_n": rms(policy_thrust - px4_thrust),
                "thrust_difference_mean_n": float(np.mean(policy_thrust - px4_thrust)),
                "thrust_correlation": float(np.corrcoef(policy_thrust, px4_thrust)[0, 1]),
            }
    return result

def write_csv(flight: dict) -> Path:
    path = flight["path"].with_name(flight["path"].stem + "_trajectory.csv")
    columns = {
        "time_s": flight["grid"] - flight["grid"][0], "phase": flight["phase"], "controller": flight["controller"],
        **{f"reference_{a}_m": flight["reference_position"][:, i] for i, a in enumerate("xyz")},
        **{f"position_{a}_m": flight["position"][:, i] for i, a in enumerate("xyz")},
        **{f"reference_velocity_{a}_mps": flight["reference_velocity"][:, i] for i, a in enumerate("xyz")},
        **{f"velocity_{a}_mps": flight["velocity"][:, i] for i, a in enumerate("xyz")},
        **{f"{a}_rad": flight["euler"][:, i] for i, a in enumerate(("roll", "pitch", "yaw"))},
        "reference_yaw_rad": flight["reference_yaw"],
        **{f"body_rate_{a}_radps": flight["rates"][:, i] for i, a in enumerate("xyz")},
        **{f"command_body_rate_{a}_radps": flight["command_rates"][:, i] for i, a in enumerate("xyz")},
        "collective_thrust_n": flight["thrust"], "command_thrust_n": flight["command_thrust"],
    }
    if "policy_rates" in flight:
        columns.update({f"jepa_body_rate_{a}_radps": flight["policy_rates"][:, i] for i, a in enumerate("xyz")})
        columns["jepa_thrust_n"] = flight["policy_thrust"]
    if flight["px4"] is not None:
        columns.update({f"px4_body_rate_{a}_radps": flight["px4"]["rates"][:, i] for i, a in enumerate("xyz")})
        columns["px4_thrust_n"] = flight["px4"]["thrust"]
    columns.update({"joint_1_goal_rad": flight["goal"][:, 0], "joint_2_goal_rad": flight["goal"][:, 1],
                    "joint_1_rad": flight["joints"][:, 0], "joint_2_rad": flight["joints"][:, 1]})
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in zip(*columns.values()):
            writer.writerow([value if isinstance(value, str) else f"{value:.6g}" for value in row])
    return path

def figure(path: Path, flights: list[dict], labels: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    figure, axes = plt.subplots(6, 1, figsize=(13, 15), sharex=True)
    first = flights[0]
    for flight, label, color in zip(flights, labels, colors):
        t = flight["grid"] - flight["grid"][0]
        error = np.linalg.norm(flight["position"] - flight["reference_position"], axis=1)
        axes[0].plot(t, flight["position"][:, 0] - first["reference_position"][0, 0], color=color, lw=1,
                     label=f"{label}: x")
        axes[0].plot(t, flight["position"][:, 2] - first["reference_position"][0, 2], color=color, lw=1, ls="--",
                     label=f"{label}: z")
        axes[1].plot(t, error, color=color, lw=1, label=label)
        axes[2].plot(t, flight["rates"][:, 0], color=color, lw=1, label=f"{label}: actual")
        axes[2].plot(t, flight["command_rates"][:, 0], color=color, lw=0.8, ls=":", label=f"{label}: command")
        axes[3].plot(t, flight["rates"][:, 1], color=color, lw=1, label=f"{label}: actual")
        axes[3].plot(t, flight["command_rates"][:, 1], color=color, lw=0.8, ls=":", label=f"{label}: command")
        axes[4].plot(t, flight["thrust"], color=color, lw=1, label=f"{label}: actual")
        axes[4].plot(t, flight["command_thrust"], color=color, lw=0.8, ls=":", label=f"{label}: command")
        axes[5].plot(t, flight["joints"][:, 0], color=color, lw=1, label=f"{label}: joint 1")
        axes[5].plot(t, flight["joints"][:, 1], color=color, lw=1, ls="--", label=f"{label}: joint 2")
        fallback = np.flatnonzero(flight["controller"] == "fallback")
        if len(fallback):
            for axis in axes:
                axis.axvline(t[fallback[0]], color=color, lw=1, ls="-.")
    t = first["grid"] - first["grid"][0]
    axes[0].plot(t, first["reference_position"][:, 0] - first["reference_position"][0, 0], color="k", lw=0.8, ls=":",
                 label="reference x")
    axes[0].plot(t, first["reference_position"][:, 2] - first["reference_position"][0, 2], color="k", lw=0.8,
                 ls="-.", label="reference z")
    axes[5].plot(t, first["goal"][:, 0], color="k", lw=0.8, ls=":", label="goal joint 1")
    axes[5].plot(t, first["goal"][:, 1], color="k", lw=0.8, ls="-.", label="goal joint 2")
    titles = ["position from the start (m)", "position error (m)", "roll rate (rad/s)", "pitch rate (rad/s)",
              "collective thrust (N)", "arm joints (rad)"]
    for axis, title in zip(axes, titles):
        axis.set_ylabel(title, fontsize=8.5)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))

    edges = [(name, t[np.flatnonzero(first["phase"] == name)]) for name in PHASES]
    for index, (name, span) in enumerate(edges):
        if len(span):
            for axis in axes:
                axis.axvspan(span[0], span[-1], color="0.5", alpha=0.06 if index % 2 else 0.0)
            axes[0].text(span[0], 1.02, name, transform=axes[0].get_xaxis_transform(), fontsize=8)
    axes[-1].set_xlabel("time from the start of the test motions (s)")
    figure.suptitle("Controller comparison (dotted: commands; dash-dot vertical: fallback to PX4)",
                    x=0.01, ha="left", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", type=Path, nargs="+", help="recordings from sim2sim/run_gazebo_test.sh")
    parser.add_argument("--labels", nargs="+", help="one label per log (default: who flew it)")
    arguments = parser.parse_args(argv)
    if arguments.labels and len(arguments.labels) != len(arguments.logs):
        parser.error("--labels needs one label for every log")
    sheet = json.loads(ev.PARAMS.read_text())
    flights = [load_flight(path, sheet) for path in arguments.logs]
    labels = arguments.labels or [(max(flight["controller_fractions"], key=flight["controller_fractions"].get))
                                  + f" ({flight['path'].stem})" for flight in flights]
    result = {"flights": {}}
    for flight, label in zip(flights, labels):
        entry = {"log": str(flight["path"]), "jepa_controlled_fraction": flight["jepa_fraction"],
                 "external_controlled_fraction": flight["external_fraction"],
                 "controller_fractions": flight["controller_fractions"],
                 "controller_events": flight["controller_events"],
                 "px4_log": (None if flight["px4"] is None
                             else {key: flight["px4"][key] for key in ("clock_offset_s", "clock_match")}),
                 "policy_inference_ms_median": float(np.median(flight["policy_ms"])) if "policy_ms" in flight else None,
                 "overall": metrics(flight, np.isin(flight["phase"], PHASES)),
                 "phases": {phase: metrics(flight, flight["phase"] == phase) for phase in PHASES
                            if np.any(flight["phase"] == phase)},
                 "trajectory_csv": str(write_csv(flight))}
        result["flights"][label] = entry
    stem = arguments.logs[0].with_name(arguments.logs[0].stem + "_comparison")
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    figure(stem.with_suffix(".png"), flights, labels)

    rows = [("position error rms / max (m)",
             lambda m: f"{m['position_error_rms_m']:.3f} / {m['position_error_max_m']:.2f}"),
            ("end-effector position error rms (m)", lambda m: f"{m['end_effector_error_rms_m']:.3f}"),
            ("vertical error rms / mean (m)",
             lambda m: f"{m['vertical_error_rms_m']:.3f} / {m['vertical_error_mean_m']:+.3f}"),
            ("velocity error rms (m/s)", lambda m: f"{m['velocity_error_rms_mps']:.3f}"),
            ("yaw error rms (deg)", lambda m: f"{m['yaw_error_rms_deg']:.2f}"),
            ("largest tilt (deg)", lambda m: f"{m['tilt_max_deg']:.1f}"),
            ("arm error rms j1 / j2 (rad)",
             lambda m: f"{m['arm_error_rms_rad'][0]:.3f} / {m['arm_error_rms_rad'][1]:.3f}"),
            ("rate command step rms (rad/s)", lambda m: f"{m['command_rate_step_rms_radps']:.3f}"),
            ("rate command - actual rms (rad/s)", lambda m: f"{m['rate_tracking_rms_radps']:.3f}"),
            ("thrust command step rms (N)", lambda m: f"{m['command_thrust_step_rms_n']:.3f}")]
    for scope in ("overall", *PHASES):
        present = [label for label in labels if scope == "overall" or scope in result["flights"][label]["phases"]]
        if not present:
            continue
        print(f"\n{scope}" + "".join(f"{label[:30]:>32s}" for label in present))
        for name, cell in rows:
            values = [cell(result["flights"][label]["overall" if scope == "overall" else "phases"]
                           if scope == "overall" else result["flights"][label]["phases"][scope]) for label in present]
            print(f"  {name:36s}" + "".join(f"{value:>32s}" for value in values))
    for label in labels:
        entry = result["flights"][label]
        start = flights[labels.index(label)]["grid"][0]
        changes = [(round(t - start, 1), name) for t, name in entry["controller_events"]]
        print(f"\n{label}: external controller flew {100 * entry['external_controlled_fraction']:.0f}% of the test phases; controller "
              f"changes (s from the test start) {changes}")
        shadow = entry["overall"].get("shadow_vs_px4")
        if shadow:
            print(f"  JEPA policy in shadow vs PX4's setpoints: rate difference rms x/y/z "
                  f"{np.round(shadow['rate_difference_rms_radps'], 3).tolist()} rad/s (correlation "
                  f"{np.round(shadow['rate_correlation'], 2).tolist()}), thrust difference rms "
                  f"{shadow['thrust_difference_rms_n']:.2f} N (mean {shadow['thrust_difference_mean_n']:+.2f}, "
                  f"correlation {shadow['thrust_correlation']:.2f})")
        if entry["px4_log"]:
            print(f"  PX4 log clock offset {entry['px4_log']['clock_offset_s']:+.3f} s "
                  f"(match {entry['px4_log']['clock_match']:.3f})")
        print(f"  trajectory: {entry['trajectory_csv']}")
    print(f"\nwritten: {stem}.json, {stem}.png")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
