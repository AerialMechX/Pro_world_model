# Onboard flight: Tarot whole-body MPC on the Orin Nano Super

This package is built by `./run.sh package` in the repository.

```
mpc/    MPC server, all on the CPU: numba learned pass + acados block OCP (no CUDA needed)
        model/jepa, model/prober          world model and whole-body prober (PROVENANCE.json)
        configs/flight_armfrozen.yaml     arm parked: fly this first
        configs/flight.yaml               same controller, arm following the planner's joint goals
        profile_planner.py                planner speed on this computer
        dry_run.py                        a recorded Gazebo flight replayed through the running server
ros2/   tarot_mpc_flight.py               flight client (PX4 offboard over uXRCE-DDS)
        arm_follow.py                     arm node
```

Both configs plan for a command acting 80 ms after its measurement (`solve_delay_steps: 8`), with a soft height
loop. They were validated in Gazebo with up to 40 ms of extra delay between the command and the motors, and in
the training simulator on randomized plants with up to 30 ms. Each request is answered in about 15 ms on the
Orin.

## 1. Setup (once per package)

PyTorch for the Jetson and the acados Python interface must already be installed in the venv.

```bash
unzip onboard_<date>.zip && cd onboard_<date>
source ~/tarot_mpc_venv/bin/activate && pip install -r requirements.txt
for d in mpc/runs/acados_build/block_*/c_generated_code; do
  (cd "$d" && make ocp_shared_lib INCLUDE_PATH=$ACADOS_SOURCE_DIR/include LIB_PATH=$ACADOS_SOURCE_DIR/lib)
done
cd mpc && python profile_planner.py --repeats 20      # the first run compiles numba (~1 min)
```

## 2. Bench checks (props off)

```bash
sudo nvpmodel -q && sudo jetson_clocks                # MAXN SUPER
cd mpc && taskset -c 4,5 python profile_planner.py   # gate: total p99 below 25 ms
```

**Dry run** (needs `mpc/recording.npz`; run with the VIO, the DDS agent and the arm node up, as in flight; nothing
goes to PX4): start the server (section 3) in terminal 1, then

```bash
python dry_run.py --loops 4                           # must print DRY RUN: OK
```

It checks the answer time (13.5–25 ms), that no request is refused, and that the commands match the recorded
flight, which also checks the Orin's numba and acados builds.

**Arm check** (arm node running, server not needed):

```bash
ros2 topic pub -r 100 /jepa/arm/goal sensor_msgs/msg/JointState "{name: [joint_1, joint_2], position: [0.70, -0.34]}"
ros2 topic echo /jepa/arm/command --field position    # must follow within ~0.1 s
```

Stop the publisher; the arm keeps its last goal. Your own arm node must subscribe to `/jepa/arm/goal` with
`KEEP_LAST` depth 1. A deeper queue drained once per cycle delays every goal by the queue length.

## 3. Flight

Terminal 1, server (wait for `listening on 127.0.0.1:5765`):

```bash
source ~/tarot_mpc_venv/bin/activate && cd mpc && mkdir -p ~/tarot_mpc_logs
taskset -c 4,5 python mpc.py serve --model wholebody --config configs/flight_armfrozen.yaml \
  --run model/jepa --checkpoint model/prober/wholebody_best.pt \
  --device cpu --threads 1 --min-answer-ms 14 --log ~/tarot_mpc_logs/server_$(date +%H%M%S).jsonl
```

Terminal 2, arm (park it in the L-shape first): `python3 ros2/arm_follow.py`

Terminal 3, flight (system Python, ROS sourced), on cores the server and VIO do not use:
`cd ros2 && taskset -c 2,3 python3 tarot_mpc_flight.py ...`

| Step | Command | Pass before the next step |
|---|---|---|
| 1 Shadow hover | `--test hover` | MPC under 25 ms, worst input under 5 sigma; send the logs |
| 2 MPC hover, arm parked | `--test hover --fly --test-time 15` | no FALLBACK, no growing height oscillation |
| 3 MPC hover 30 s | `--test hover --fly --test-time 30` | as step 2 |
| 4 Arm free | server with `configs/flight.yaml`, `--test arm --fly` | only after the arm check passes |

**Abort at once** (Ctrl+L, or the RC switch) if the height starts to bob with growing amplitude. Any failed safety
check hands control back to PX4 position hold, then the vehicle settles and lands.

## 4. After each flight

Bring back `~/tarot_mpc_logs/flight_*.npz`, `server_*.jsonl` and `server_*.npz` (the exact inputs of every solve),
and the rosbags of the PX4/arm and VIO topics.

## 5. If something fails

| Message | Fix |
|---|---|
| `total` p99 above 25 ms | MAXN SUPER, `jetson_clocks`, `taskset`; nothing else on those cores |
| `FALLBACK: position error` with height bobbing | stop; send the logs |
| `/jepa/arm/command` lags its goal | the arm node's goal queue is deeper than 1 |
| server cannot load the solver | rebuild it (section 1) |
| dry run `commands as recorded` FAIL | the package and its recording do not match: rebuild the package |
