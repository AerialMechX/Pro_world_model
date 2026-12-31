# wm_exp

JEPA world-model variants for the Tarot whole-body MPC of [Pro_world_model](../README.md), their trained weights,
and a wrapper that flies them with the base planner without changing the base code.

Recommended: the `hybrid` model, seed 0 (`weights/hybrid/seed0/`), with the flight configs in `config/flight/`.

## Results

[Method and simulator results](results/README.md)

In the training simulator (latency 3, 1 solver round) the hybrid tracks the 180 randomized plants with a median error
of 3.1 cm, against 4.6 cm for a base checkpoint flown with the base planner on the same flights. With 1 round it
loses more flights on extreme plants (36 of 120 against 19); 2 rounds bring this to 22.

## Setup

This folder sits inside the base repository, at commit `e6d377d`:

```
Pro_world_model/
  wm_exp/
```

Two Python 3.12 environments, one for flying and one for training (their package versions differ). The flying one is
the base repository's `.venv` (one made with the base README works: the package versions are the same):

```bash
cd Pro_world_model
python3.12 -m venv .venv && source .venv/bin/activate
cd wm_exp
./setup.sh              # simulator, Gazebo and onboard packages; builds acados v0.5.5 in $HOME/acados if missing

python3.12 -m venv .venv_train && source .venv_train/bin/activate
./setup.sh train        # training packages (step 4 only)
```

Activate `Pro_world_model/.venv` for steps 1-3 and for `data`, `measure-A` and `suite`; `wm_exp/.venv_train` for
`train`, `prober` and `evaluate`. Every command below runs in `wm_exp/`.

System tools: git, cmake, a C compiler, zip and rsync.

For Gazebo, install the system dependencies listed in the [base README](../README.md) (section 5), then:

```bash
./run.sh setup-gazebo
```

Differences from the base setup: acados is pinned to v0.5.5 (an existing `$HOME/acados` is used, with a note if it
is another version); training uses torch 2.14.1 (the shipped weights were trained with its CUDA 12.6 build, `pip`
installs the CUDA 13.0 one; both work); no file of the base repository is changed.

## 1. Test in the training simulator

```bash
./run.sh check          # one flight; expect a position RMSE of about 5.03 cm
./run.sh suite          # 336 flights, about 10 minutes
./run.sh score          # compares every suite in runs/suite/
```

`score` prints the median position error, the lost flights and the planner step time of each suite, and the paired
difference of each suite against the first one listed.

## 2. Test in Gazebo

```bash
./run.sh gazebo --seeds 0 1 2
```

Recordings and `summary.json` go to `runs/gazebo_hybrid_s0_<time>/`. To compare with the base model, run
`./run.sh gazebo --seeds 0 1 2` in the base repository (`cd ..`) on the same computer and compare the two `summary.json` files
(`controller_success`, tracking errors, fallback fractions).

## 3. Fly the vehicle

Record one Gazebo flight with the arm parked, then build the package:

```bash
FLIGHT=config/flight/flight_armfrozen.yaml ./run.sh gazebo --trajectories circle --seeds 0
./run.sh package --recording runs/gazebo_hybrid_s0_<time>/circle_seed0_mpc_wholebody_processes/mpc_diagnostics.npz
```

This builds `dist/onboard_hybrid_seed0_<date>/` and its zip. Copy it to the Orin and follow the package's `README.md`,
with two commands replaced (run in `mpc/`):

| Package `README.md` | Use instead |
|---|---|
| `python profile_planner.py ...` | `python wm_exp/onboard/wm_planner.py profile ...` |
| `python mpc.py serve ...` | `python wm_exp/onboard/wm_planner.py serve ...` |

The options stay the same. Everything else is unchanged: solver build, dry run, arm check, flight client, arm node and
flight steps.

## 4. Train a model

The shipped weights were trained on a dataset made with the base generator and its unchanged `configs/datagen.yaml`
(the base repository ships no data):

```bash
./run.sh data           # 4 shards of 5,000 trajectories, seeds 20000-20003 (about 31 GiB)
./run.sh train          # 40,000 steps -> runs/hybrid_s0/jepa
./run.sh prober         # 6,000 steps  -> runs/hybrid_s0/prober
MODEL=runs/hybrid_s0 ./run.sh evaluate
MODEL=runs/hybrid_s0 ./run.sh measure-A
MODEL=runs/hybrid_s0 ./run.sh suite
```

If `data` stops with "the numba backend does not reproduce NumPy's arithmetic on this machine", add
`--backend numpy`: the same trajectories, slower.

The trainer splits the episodes with the base split rule and seed (80/10/10, whole domain and reference groups), so
the split is the one `./run.sh split` in the base repository gives for this data; it is recorded in
`jepa/data_index.json` and the prober uses it. `measure-A` writes `planner.json`, which the planner needs.
`VARIANT=` and `SEED=` select another model; `MODEL=runs/hybrid_s0` then tests, packages or flies it in steps 1-3
(its suites are named `runs_hybrid_s0_<flight config>`).

## What differs from the base repository

**World model.** The hybrid encoder: a 32-dim global TCN latent next to four 8-dim part latents (body, joint 1,
joint 2, gripper and payload), trained with the base JEPA loss plus a state anchor (weight 0.1, training only). Same
inputs, latent size, history, predictor, prober and training settings as the base model.

**Planner.** The base MPC with one change: the body-rate time constant is set from one shared response
$G = [136.9,\ 113.4,\ 30.8]\ \mathrm{s^{-1}}$,

$$\tau_{\text{planner}} = \frac{1}{G - \operatorname{median}A}$$

where $\operatorname{median}A$ comes from the model's `planner.json`. The learned residual is corrected so the
predicted trajectory stays the model's own (`compensation: consistent`). Everything else in the flight configs is the
base configuration.

## Settings

| Settings | File |
| --- | --- |
| Flight controller, 1 solver round | `config/flight/flight.yaml`, `config/flight/flight_armfrozen.yaml` (arm parked) |
| Flight controller, 2 solver rounds | `config/flight/flight_r2.yaml`, `config/flight/flight_r2_armfrozen.yaml` |
| World-model training | `config/train/<variant>.yaml` |
| Model weights and `planner.json` | `weights/<variant>/seed<k>/` |

2 solver rounds lose fewer flights on extreme plants and take about 1.6 times the planner step time.

```bash
./run.sh --help
```
