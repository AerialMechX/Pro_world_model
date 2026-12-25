# Pro World Model

Tarot aerial-manipulator physics, dataset generation, JEPA world-model training, whole-body prober training, closed-loop simulator and PX4/Gazebo testing, and the onboard flight package.

## Results

[Simulation and Gazebo](results/simulation/) · [Hardware flights](results/hardware/)

## Setup

Run commands from this repository's root.

Use Python 3.12 or newer. Create an environment, or activate your existing `aerial_jepa` environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 1. Generate and split the dataset

```bash
./run.sh data --workers 8
./run.sh validate
./run.sh split
```

Defaults: 20,000 trajectories, 10 seconds each. The split targets 80% training, 10% validation, and 10% testing. Episodes sharing a hardware domain or reference stay together, so exact counts can differ. Splits are saved in `data/splits.json`; archives are not duplicated.

## 2. Train JEPA

```bash
./run.sh jepa
```

Runs 40,000 steps using `configs/jepa.yaml`. CUDA is selected when available; otherwise CPU is used. The selected checkpoint is `runs/jepa/checkpoints/pretrain_best.pt`.

## 3. Train the whole-body prober

```bash
./run.sh prober
```

Freezes JEPA and trains a four-member prober ensemble for 6,000 steps on up to 4,800 training episodes. Saves `runs/prober/wholebody_best.pt` and validation/test reports. The prober uses JEPA's recorded episode split.

## 4. Test predictions

```bash
./run.sh evaluate

# Evaluate all held-out episodes of the default 20,000-trajectory dataset.
./run.sh evaluate --eval-episodes 20000
```

The default evaluation samples up to 300 episodes per split. Reports contain prediction errors and comparisons with nominal dynamics and holding the current state:

```text
runs/prober/wholebody_prediction_val.json
runs/prober/wholebody_prediction_test.json
```

## 5. Test in Gazebo

Requires Linux, ROS 2 Humble, Gazebo Harmonic, PX4 SITL, MicroXRCEAgent, matching `px4_msgs`, `ros_gz_bridge`, `gz_ros2_control`, and a built acados installation. These system dependencies must already be installed. ROS nodes use `/usr/bin/python3`.

Set these paths if your installations differ:

```bash
export PX4_DIR="$HOME/PX4-Autopilot"
export PX4_WS="$HOME/px4_ws"
export GZ_ROS2_CONTROL_WS="$HOME/gz_ros2_control"
export ACADOS_SOURCE_DIR="$HOME/acados"

python -m pip install -e "$ACADOS_SOURCE_DIR/interfaces/acados_template"
./run.sh setup-gazebo
./run.sh benchmark
./run.sh gazebo
```

Setup installs the Tarot model and airframe into PX4, enables rate-setpoint publication, rebuilds SITL, and builds the arm servo plugin. The benchmark measures the flight controller's solve time against the 40 ms planning period.

Gazebo flies the same controller as the vehicle (`configs/flight.yaml`). The MPC server holds each answer to at least 14 ms, the Orin's answer time the controller is tuned for; set `MPC_MIN_ANSWER_MS` to change it.

The default headless suite compares PX4 with learned whole-body MPC on circle, figure-eight, and helix trajectories. Recordings, process logs, and `summary.json` go to `runs/gazebo_<timestamp>/`. Check `controller_success` and controller fractions for fallback use.

For a shorter suite or repeated reference seeds:

```bash
./run.sh gazebo --trajectories circle --seeds 0 --combined 12
./run.sh gazebo --trajectories circle figure8 helix --seeds 0 1 2
```

## 6. Test in the training simulator

```bash
./run.sh simulate                                            # nominal plant, arm moving, 12 s
./run.sh simulate --scenario hover_free_flight               # arm parked
./run.sh simulate --domain id --domain-seed 100              # a randomized plant (also: boundary)
./run.sh simulate --actuation-delay 3                        # 30 ms more delay than the planner models
./run.sh simulate --push 6 0.25 8 0 0                        # 8 N push at 6 s for 0.25 s
```

The planner flies the collection's plant through its rate loop, with 3 ticks between a request and its command (`--latency-steps`, the Orin's answer time). Results go to `runs/simulate/` (JSON summary and per-tick rows); the command exits with 1 if the run is lost (planner refusal or more than 2 m from the reference). Check new controller settings here with 0–3 ticks of `--actuation-delay` and on randomized plants before Gazebo.

## 7. Fly the vehicle

```bash
./run.sh package --recording runs/gazebo_<time>/<flight>_processes/mpc_diagnostics.npz
```

Builds `dist/onboard_<date>/` and its zip from `runs/jepa` and `runs/prober` (or `--run`, `--checkpoint`): the server code, both flight configs, the model, the block solver's generated C sources, the flight client and arm node. The recording is the server's request log of a Gazebo flight with the same model and `configs/flight_armfrozen.yaml`; the package's `dry_run.py` replays it on the Orin. Copy the zip to the Orin and follow `onboard/README.md` (included in the package).

## Resume or change settings

```bash
./run.sh data --resume --workers 8
./run.sh jepa --resume
```

The whole-body prober has no resume option. To retrain it, use a new output directory and select that checkpoint when testing:

```bash
./run.sh prober --output runs/prober_v2
./run.sh evaluate --output runs/prober_v2 --eval-episodes 20000
./run.sh gazebo --checkpoint runs/prober_v2/wholebody_best.pt
```

| Settings | File |
| --- | --- |
| Physics and hardware | `configs/hardware/tarot_real.yaml`, `configs/simulation/default.yaml` |
| Data generation | `configs/datagen.yaml` |
| JEPA and dataset selection | `configs/jepa.yaml` |
| Collection/prober dynamics | `configs/mpc.yaml` |
| Flight controller (simulator, Gazebo, vehicle) | `configs/flight.yaml`, `configs/flight_armfrozen.yaml` (arm parked) |

## Optional latent-state prober

For decoding physical states directly from latents and plotting held-out predictions:

```bash
python -m JEPA.train probe --config configs/jepa.yaml
python -m JEPA.evaluate --run runs/jepa --split test
python -m JEPA.visualize --run runs/jepa --split test
```

This writes `runs/jepa/checkpoints/probe_best.pt`; Gazebo MPC uses the whole-body prober from step 3.

```bash
./run.sh --help
./run.sh data --help
./run.sh jepa --help
./run.sh prober --help
./run.sh evaluate --help
./run.sh gazebo --help
```

Generated data, caches, checkpoints, and logs are excluded from Git.
