#!/usr/bin/env bash
# One-time setup of a Python 3.12 environment (the active one). Checks the base repository (Pro_world_model) this
# folder sits in.
#   ./setup.sh            # simulator, planner, Gazebo and onboard packages (requirements_sim.txt); builds acados
#                         # v0.5.5 if needed and installs its Python interface and template renderer
#   ./setup.sh train      # training packages (requirements_train.txt), in a separate environment
# Environment: PRO_ROOT (default: the parent folder), ACADOS_SOURCE_DIR (default $HOME/acados, as the base README).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PRO_ROOT=${PRO_ROOT:-$HERE/..}
ACADOS_SOURCE_DIR=${ACADOS_SOURCE_DIR:-$HOME/acados}
PRO_COMMIT=e6d377d       # base repository commit the shipped results were produced with
ACADOS_TAG=v0.5.5

if [ ! -f "$PRO_ROOT/mpc.py" ]; then
  echo "no base repository at $PRO_ROOT: place this folder inside Pro_world_model (or set PRO_ROOT)" >&2; exit 1
fi
have=$(git -C "$PRO_ROOT" rev-parse --short=7 HEAD 2>/dev/null || echo unknown)
[ "$have" = "$PRO_COMMIT" ] || echo "note: Pro_world_model is at $have; results were produced at $PRO_COMMIT"

if [ "${1:-}" = train ]; then
  python -m pip install -r "$HERE/requirements_train.txt"
  echo "training environment ready"
  exit 0
fi

if [ ! -f "$ACADOS_SOURCE_DIR/lib/libacados.so" ]; then
  echo "building acados $ACADOS_TAG in $ACADOS_SOURCE_DIR"
  [ -d "$ACADOS_SOURCE_DIR/.git" ] || git clone --branch "$ACADOS_TAG" --recurse-submodules \
      https://github.com/acados/acados.git "$ACADOS_SOURCE_DIR"
  mkdir -p "$ACADOS_SOURCE_DIR/build" && cd "$ACADOS_SOURCE_DIR/build"
  # x86_64: the tested build; aarch64 (Orin): acados' own BLASFEO / HPIPM targets
  targets=()
  [ "$(uname -m)" = x86_64 ] && targets=(-DBLASFEO_TARGET=X64_AUTOMATIC -DHPIPM_TARGET=GENERIC)
  cmake -DCMAKE_BUILD_TYPE=Release -DACADOS_WITH_OPENMP=OFF -DACADOS_WITH_QPOASES=OFF -DACADOS_WITH_OSQP=OFF \
        "${targets[@]}" ..
  make install -j"$(nproc)"
  cd "$HERE"
fi
acados_version=$(git -C "$ACADOS_SOURCE_DIR" describe --tags 2>/dev/null || echo unknown)
[ "$acados_version" = "$ACADOS_TAG" ] || echo "note: acados in $ACADOS_SOURCE_DIR is $acados_version; results were produced with $ACADOS_TAG"
python -m pip install -r "$HERE/requirements_sim.txt"
python -m pip install -e "$ACADOS_SOURCE_DIR/interfaces/acados_template"
# acados asks interactively for its template renderer on first use; fetch it now
[ -x "$ACADOS_SOURCE_DIR/bin/t_renderer" ] || ACADOS_SOURCE_DIR="$ACADOS_SOURCE_DIR" \
  python -c "from acados_template.utils import get_tera; get_tera(force_download=True)"
echo "simulator environment ready (./run.sh sets ACADOS_SOURCE_DIR, LD_LIBRARY_PATH and PRO_ROOT itself)"
