"""Check archive integrity and report outcomes: python3 -m datagen.validate RUN."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from phy_simulator.state import OBSERVATION_NAMES
from .export import SCHEMA_VERSION, SUPPORTED_SCHEMAS, load_trajectory
from .runner import _check_command_quality, _load_terminal_errors, trajectory_id_for
from .scenarios import scenario_schedule
from .flight_stack import RATE_ACTION_NAMES
from .sensor_streams import FLIGHT_OBSERVATION_NAMES

def validate_dataset(directory: Path | str) -> dict:
    root = Path(directory)
    run = json.loads((root / "run_config.json").read_text())
    if run["schema_version"] not in SUPPORTED_SCHEMAS:
        raise ValueError("unsupported run schema")

    labelled = run["schema_version"] != SUPPORTED_SCHEMAS[0]
    current = run["schema_version"] == SCHEMA_VERSION
    for name, key in (("hardware_config.yaml", "hardware_sha256"), ("simulation_config.yaml", "simulation_sha256")):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != run["config_sources"][key]:
            raise ValueError(f"configuration copy changed: {name}")
    for name, digest in run["source_sha256"].items():
        if hashlib.sha256((root / "source" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"source snapshot changed: {name}")
    manifest_path = root / run["manifest_name"]
    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()] if manifest_path.exists() else []
    paths = sorted(root.glob("traj-*.npz"))
    identifiers = [entry["trajectory_id"] for entry in manifest]
    if len(identifiers) != len(set(identifiers)) or set(identifiers) != {path.stem for path in paths}:
        raise ValueError("manifest must contain each archive exactly once")
    expected = {trajectory_id_for(i,name,run['seed']): name for i,name in enumerate(
        scenario_schedule(run['scenarios'],run['num_trajectories'],run['seed']))}
    errors = _load_terminal_errors(root,set(expected),run['run_fingerprint']) if labelled else {}
    errors = {key:value for key,value in errors.items() if key not in identifiers}
    if set(identifiers) | set(errors) != set(expected):
        raise ValueError("incomplete run: each scheduled episode needs an archive or terminal failure record")
    rates = run["rates"]
    summaries = []
    for path in paths:
        data = load_trajectory(path)
        if str(data['schema_version']) != run['schema_version']:
            raise ValueError('archive schema differs from run schema')
        metadata = json.loads(str(data["metadata_json"]))
        if metadata.get("run_fingerprint") != run["run_fingerprint"]:
            raise ValueError(f"run fingerprint mismatch: {path.name}")
        if str(data["trajectory_id"]) != path.stem or str(data['scenario']) != expected[path.stem]:
            raise ValueError(f"archive identity mismatch: {path.name}")
        time = data["time"]
        np.testing.assert_allclose(np.diff(time), 1 / rates["log_hz"], atol=1e-10, rtol=0)
        if abs(time[0]) > 1e-10 or time[-1] > run['duration_s'] + 1e-10:
            raise ValueError('invalid episode time range')
        rate_interface = metadata.get("action_interface") == "body_rate_thrust"
        expected_observations = FLIGHT_OBSERVATION_NAMES if rate_interface else OBSERVATION_NAMES
        if current and tuple(str(name) for name in data['observation_names']) != expected_observations:
            raise ValueError(f'observation channels differ from the {SCHEMA_VERSION} schema: {path.name}')
        if labelled:
            np.testing.assert_allclose(metadata['duration_s'], time[-1], atol=1e-10)
            np.testing.assert_allclose(metadata['planned_duration_s'], run['duration_s'], atol=1e-10)
            if bool(metadata['terminated_early']) != bool(time[-1] < run['duration_s']-1e-10):
                raise ValueError('early-termination label does not match episode length')
            if metadata['terminated_early'] and not metadata.get('termination_reason'):
                raise ValueError('truncated episode needs a termination reason')
            if metadata['valid_transitions'] != len(time)-1:
                raise ValueError('valid transition count mismatch')
            if bool(metadata['task_success']) != (not metadata['failure_reasons']):
                raise ValueError('task outcome and failure reasons disagree')
            if metadata['action_interface'] not in ('motor_throttle', 'body_rate_thrust') or metadata['action_interface'] != run['action_interface']:
                raise ValueError('unsupported action interface')
        else:
            np.testing.assert_allclose(time[-1], run["duration_s"], atol=1e-10)
            if not metadata.get('task_success'):
                raise ValueError('v4 does not support labelled failed episodes')
        names = list(data["state_names"])
        state = data["states"]
        np.testing.assert_allclose(state[:, names.index("simulation_time")], time, atol=1e-9, rtol=0)
        for prefix in ("quaternion_", "payload_quaternion_"):
            indices = [i for i, name in enumerate(names) if name.startswith(prefix)]
            if len(indices) == 4:
                np.testing.assert_allclose(np.linalg.norm(state[:, indices], axis=1), 1, atol=1e-8)
        if data["actions_requested_sequence"].shape[1] != rates["control_hz"] // rates["log_hz"]:
            raise ValueError("requested-action sequence has the wrong sampling rate")
        if data["actions_applied_sequence"].shape[1] != rates["physics_hz"] // rates["log_hz"]:
            raise ValueError("applied-action sequence has the wrong sampling rate")
        if rate_interface:
            if tuple(data['action_names']) != RATE_ACTION_NAMES:
                raise ValueError("rate/thrust action names do not match the interface")
            for kind in ('requested', 'applied'):
                if np.any(data[f'actions_{kind}_sequence'][..., 3] < 0):
                    raise ValueError("negative collective thrust")
        else:
            for kind in ('requested','applied'):
                if np.any(data[f'actions_{kind}_sequence'][..., :4] < 0) or np.any(data[f'actions_{kind}_sequence'][..., :4] > 1):
                    raise ValueError("motor throttle outside [0,1]")
        limit = run["limits"]["max_motor_command_slew_rms_per_s"]
        slew = _check_command_quality(data["motor_commands_requested_sequence"] if rate_interface else data["actions_requested_sequence"],
                                      rates["physics_hz"] if rate_interface else rates["control_hz"], float('inf') if labelled else limit)
        np.testing.assert_allclose(slew, metadata["motor_command_slew_rms_per_s"], atol=1e-12)
        if labelled and bool(metadata['controller_quality_passed']) != bool(slew <= limit):
            raise ValueError('controller-quality label mismatch')
        summaries.append({"trajectory": path.name, "scenario": str(data["scenario"]),
                          "transitions": len(time) - 1, "domain": metadata["domain_group"],
                          "task_success":metadata['task_success'],
                          "episode_status":metadata.get('episode_status','success'),
                          "grasp_events": metadata["num_grasp_events"], "release_events": metadata["num_release_events"],
                          "slip_events": metadata["num_slip_events"], "motor_command_slew_rms_per_s": slew,
                          "maximum_observation_age_s": float(np.max(time - data["observation_time"]))})
    successes = sum(bool(row['task_success']) for row in summaries)
    if labelled:
        summary = json.loads((root/'run_summary.json').read_text())
        expected_summary = {'run_fingerprint':run['run_fingerprint'],'planned_episodes':run['num_trajectories'],
            'archived_episodes':len(paths),'successful_episodes':successes,'failed_episodes_saved':len(paths)-successes,
            'episodes_without_archive':len(errors),'complete':True,'all_tasks_successful':successes==run['num_trajectories']}
        if summary != expected_summary:
            raise ValueError('run summary does not match archives and terminal failures')
    return {"passed": True, "schema_version": run['schema_version'], "run_fingerprint": run["run_fingerprint"],
            "trajectories": len(paths), "transitions": sum(row["transitions"] for row in summaries),
            "successful_episodes":successes,"failed_episodes_saved":len(paths)-successes,
            "episodes_without_archive":len(errors),"rates": rates, "episodes": summaries}

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        report = validate_dataset(args.directory)
    except (OSError, KeyError, ValueError, AssertionError) as error:
        parser.exit(1, f"dataset check failed: {error}\n")
    target = args.directory / "validation_report.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"PASS integrity: {report['trajectories']} trajectories, {report['transitions']} transitions, "
          f"{report['rates']['log_hz']} Hz; outcomes: {report['successful_episodes']} successful, "
          f"{report['failed_episodes_saved']} failed saved, {report['episodes_without_archive']} without archive; {target}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
