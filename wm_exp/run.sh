#!/usr/bin/env bash
# One entry point for every stage, as the base repository's run.sh: ./run.sh STAGE [options].
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
REPO=$PWD
PYTHON=${PYTHON:-python3}
export PRO_ROOT=$(cd "${PRO_ROOT:-$REPO/..}" && pwd)
export ACADOS_SOURCE_DIR=${ACADOS_SOURCE_DIR:-$HOME/acados}
export LD_LIBRARY_PATH=$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$REPO/.cache/matplotlib}

VARIANT=${VARIANT:-hybrid}
SEED=${SEED:-0}
TRAIN_DIR=${TRAIN_DIR:-runs/${VARIANT}_s${SEED}}
if [ -n "${MODEL:-}" ]; then NAME=$(echo "${MODEL%/}" | sed "s#\.\./##g; s#^\./##; s#^/##; s#/#_#g"); else MODEL=weights/$VARIANT/seed$SEED; NAME=${VARIANT}_s${SEED}; fi
FLIGHT=${FLIGHT:-config/flight/flight.yaml}
SUITE_NAME=${NAME}_$(basename "$FLIGHT" .yaml)
MODEL_ARGS=(--run "$MODEL/jepa" --checkpoint "$MODEL/prober/wholebody_best.pt")
PLANNER=onboard/wm_planner.py

stage=${1:-help}
[ $# -eq 0 ] || shift
case "$stage" in
  setup) exec ./setup.sh "$@" ;;
  data)
    data=$PRO_ROOT/data/tarot_20k
    for k in 0 1 2 3; do
      (cd "$PRO_ROOT" && "$PYTHON" -m datagen.generate --config configs/datagen.yaml --num-trajectories 5000 \
         --workers 8 --seed $((20000 + k)) --output-dir "$data/shard_$k" "$@" &&
       "$PYTHON" -m datagen.validate "$data/shard_$k")
    done
    mkdir -p data && ln -sfn "$data" data/tarot_20k ;;
  train) exec "$PYTHON" -m training.train full --config "config/train/$VARIANT.yaml" --set "seed=$SEED" \
           --run-dir "$TRAIN_DIR/jepa" "$@" ;;
  prober) exec "$PYTHON" "$PLANNER" train-prober --run "$TRAIN_DIR/jepa" --output "$TRAIN_DIR/prober" "$@" ;;
  evaluate)
    "$PYTHON" -m training.evaluate --run "$MODEL/jepa" "$@"
    "$PYTHON" -m training.visualize --run "$MODEL/jepa"
    exec "$PYTHON" "$PLANNER" evaluate-prober --run "$MODEL/jepa" --output "$MODEL/prober" ;;
  measure-A) exec "$PYTHON" scripts/measure_A.py "${MODEL_ARGS[@]}" "$@" ;;
  check) exec "$PYTHON" "$PLANNER" simulate --model wholebody --config "$FLIGHT" "${MODEL_ARGS[@]}" \
           --device cpu --threads 1 --scenario aggressive_coupled_manoeuvres --domain id --domain-seed 1 \
           --latency-steps 3 --sim-dir runs/check "$@" ;;
  simulate) exec "$PYTHON" "$PLANNER" simulate --model wholebody --config "$FLIGHT" "${MODEL_ARGS[@]}" \
              --device cpu --threads 1 --latency-steps 3 --sim-dir "runs/simulate/$(date +%Y%m%d_%H%M%S)" "$@" ;;
  suite) exec "$PYTHON" scripts/suite.py run "${MODEL_ARGS[@]}" --config "$FLIGHT" --out "runs/suite/$SUITE_NAME" "$@" ;;
  score) [ $# -gt 0 ] || set -- runs/suite/*/
         exec "$PYTHON" scripts/suite.py score "$@" ;;
  benchmark) exec "$PYTHON" "$PLANNER" benchmark --model wholebody --config "$FLIGHT" "${MODEL_ARGS[@]}" "$@" ;;
  profile) exec "$PYTHON" "$PLANNER" profile --config "$FLIGHT" "${MODEL_ARGS[@]}" "$@" ;;
  setup-gazebo) cd "$PRO_ROOT" && exec ./run.sh setup-gazebo "$@" ;;
  gazebo) exec "$PYTHON" "$PLANNER" run sim2sim/run_mpc_suite.py --output "runs/gazebo_${NAME}_$(date +%Y%m%d_%H%M%S)" \
            --config "$FLIGHT" "${MODEL_ARGS[@]}" "$@" ;;
  package) if [ "$MODEL" = "weights/$VARIANT/seed$SEED" ]; then
             PYTHON="$PYTHON" exec onboard/package.sh --variant "$VARIANT" --seed "$SEED" "$@"
           else
             PYTHON="$PYTHON" exec onboard/package.sh --model "$MODEL" "$@"
           fi ;;
  help|--help|-h)
    cat <<'HELP'
Usage: [VARIANT=hybrid] [SEED=0] [MODEL=DIR] [FLIGHT=CONFIG] ./run.sh STAGE [options]

  setup         Install packages and build acados (./run.sh setup train: also the training packages).
  data          Generate 20,000 Tarot trajectories (4 shards) in the base repository; link data/tarot_20k.
  train         Train world model VARIANT with SEED (40,000 steps) into runs/<variant>_s<seed>/jepa.
  prober        Train the whole-body prober (6,000 steps) into runs/<variant>_s<seed>/prober.
  evaluate      Prediction reports and figures of MODEL, and its prober's validation/test report.
  measure-A     Median A of MODEL along 66 flights; writes MODEL/planner.json (used with the shared G).
  check         One simulator flight to check the installation (README, step 1).
  simulate      One simulator flight; base simulate options (--scenario, --domain, --domain-seed, ...).
  suite         336 simulator flights of MODEL into runs/suite/<model>_<flight config>; continues a stopped one.
  score         Compare suites (default: every folder in runs/suite/); the first one is the reference.
  benchmark     Planner solve time (base benchmark).
  profile       Planner timing by part, as the onboard profile_planner.py.
  setup-gazebo  The base repository's Gazebo setup (Tarot model, PX4 SITL, servo plugin).
  gazebo        The base Gazebo suite (PX4 and MPC trials) with MODEL; writes runs/gazebo_<model>_<time>/.
  package       Orin package of MODEL in dist/ (--recording FILE: a Gazebo flight for the dry run).

Model: the shipped weights/<VARIANT>/seed<SEED>/ (default hybrid, 0), or MODEL=DIR for any folder holding jepa/,
prober/ and planner.json, such as runs/hybrid_s0 after train, prober and measure-A.
FLIGHT: config/flight/flight.yaml (default, 1 solver round), flight_armfrozen.yaml (arm parked),
flight_r2.yaml / flight_r2_armfrozen.yaml (2 rounds). Options after STAGE go to the stage's command and
override its defaults. PYTHON selects the interpreter; PRO_ROOT (default: the base repository this folder sits in) and
ACADOS_SOURCE_DIR (default $HOME/acados) are set for every stage.

Examples:
  ./run.sh setup
  ./run.sh check
  ./run.sh suite --jobs 4
  FLIGHT=config/flight/flight_r2.yaml ./run.sh suite
  ./run.sh score runs/suite/hybrid_s0_flight runs/suite/hybrid_s0_flight_r2
  ./run.sh simulate --scenario hover_free_flight --domain boundary --domain-seed 3
  ./run.sh data --workers 16
  VARIANT=hybrid SEED=0 ./run.sh train
  ./run.sh prober --device cuda
  MODEL=runs/hybrid_s0 ./run.sh measure-A && MODEL=runs/hybrid_s0 ./run.sh suite
  FLIGHT=config/flight/flight_armfrozen.yaml ./run.sh gazebo --seeds 0 1 2
  ./run.sh package --recording runs/gazebo_hybrid_s0_<time>/<flight>_processes/mpc_diagnostics.npz
HELP
    ;;
  *) echo "Unknown stage: $stage (use ./run.sh --help)" >&2; exit 2 ;;
esac
