#!/usr/bin/env python
"""Run the base repository's planner (``mpc.py``: train-prober, evaluate-prober, simulate, benchmark, serve; plus
``profile`` for the planner profiler and ``run SCRIPT ...`` for any other base script) with a world model from this
repository, without changing the base repository's code.

The base repository is found through ``PRO_ROOT`` (default: the folder this repository sits in, Pro_world_model or
an onboard package's mpc/) and is put first on ``sys.path``, so ``JEPA``, ``datagen``, ``phy_simulator``, ``mpc`` and ``fast_learned`` come from it
unchanged. This file:

1. loads ``model/`` (this repository) under the private name ``wm_exp_model``, so nothing shadows ``JEPA``;
2. builds the world model in ``mpc.WorldContext.__init__`` with ``model.main.LatentWorldModel`` when the checkpoint
   comes from this repository (its model config has ``encoder``); other checkpoints load as before;
3. reads the ``wm_planner:`` section of the flight config (the base config reader rejects unknown keys, so the
   section is taken out first) and sets ``learned_backend`` from it;
4. runs the prober window loader and the flight loop with the model's history (the loader's ``H = 40`` is fixed;
   the 125-step model needs its own), padding short histories with their first row as training does;
5. with ``learned_backend: numba``, installs the compiled pass for split / hybrid / per-part models
   (onboard/fast_learned_parts.py); TCN models use the base compiled pass;
6. sets the planner's body-rate response G (below).

Planner response G (``wm_planner.response_G: [roll, pitch, yaw]`` in 1/s)
--------------------------------------------------------------------------
The planner's body-rate model is ``d(omega)/dt = (1/tau + A)(u - omega) + B qdd + C (q - q0) + r_w``, with ``tau``
from the prober's sheet and ``A, B, C, r_w`` predicted by the world model. With ``response_G`` the planner's ``tau``
is set per axis to ``1 / (G - A_med)``, where ``A_med`` is the model's median A along flights
(``planner.json`` next to the run's ``jepa/`` folder), so the planner's response ``1/tau + A`` is about G for every
model. With ``compensation: consistent`` every learned pass adds ``(1/tau_model - 1/tau)(u - omega)`` to ``r_w`` along
the plan it was computed for, so the predicted trajectory along that plan is the model's own and only the slope
changes. The world model and the prober are not changed. Without ``response_G`` the planner is unchanged.

Settings (``config/flight/``): G = [136.9, 113.4, 30.8] (one value for all models), consistent compensation;
flight.yaml / flight_armfrozen.yaml 1 acados round (default), flight_r2*.yaml 2 rounds.
"""
from __future__ import annotations

import atexit
import importlib.util
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
# this repository sits inside the base code: Pro_world_model/wm_exp, or mpc/wm_exp in an onboard package
PRO = Path(os.environ.get("PRO_ROOT", REPO.parent)).resolve()
if not (PRO / "mpc.py").exists():
    sys.exit(f"wm_planner: {PRO} has no mpc.py; place this folder inside Pro_world_model or set PRO_ROOT")
while str(PRO) in sys.path:
    sys.path.remove(str(PRO))
sys.path.insert(0, str(PRO))
# Paths on the command line are relative to where this is started (an existing --config / --run / --checkpoint
# relative to the base repository, such as configs/flight.yaml, is still found there); then work from its root, where its
# configs and generated solver folders live.
_PATH_FLAGS = ("--config", "--run", "--checkpoint", "--sim-dir", "--output", "--recording")
for _i, _arg in enumerate(sys.argv[:-1]):
    if _arg in _PATH_FLAGS and not Path(sys.argv[_i + 1]).is_absolute():
        _p = Path(sys.argv[_i + 1])
        if _p.exists() or _arg in ("--sim-dir", "--output") or not (PRO / _p).exists():
            sys.argv[_i + 1] = str(_p.resolve())
os.chdir(PRO)


def _load(name: str, init: Path, package: Path | None = None):
    spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(package)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wm_model = _load("wm_exp_model", REPO / "model/__init__.py", REPO / "model")
from wm_exp_model.longer_history import pad_history  # noqa: E402

import torch  # noqa: E402
import yaml  # noqa: E402

import mpc  # noqa: E402  (base repository)

SETTINGS: dict = {}          # the flight config's wm_planner section
INFO = {"wm_planner": SETTINGS, "tau_model": None, "tau_planner": None, "A_median": None, "plans": 0, "passes": 0}


# --------------------------------------------------------------------------------------------- 3. flight config
_original_read_config = mpc.read_config


def _read_config(path=None):
    if path is None:
        return _original_read_config(path)
    data = yaml.safe_load(Path(path).read_text()) or {}
    ours = data.pop("wm_planner", None) or {}
    unknown = set(ours) - {"response_G", "compensation", "learned_backend"}
    if unknown:
        raise ValueError(f"unknown wm_planner settings: {sorted(unknown)}")
    if ours.get("compensation", "consistent") not in ("consistent", "none"):
        raise ValueError("wm_planner.compensation must be consistent or none")
    SETTINGS.clear()
    SETTINGS.update(ours)
    if "learned_backend" in ours:
        data["learned_backend"] = ours["learned_backend"]
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        yaml.safe_dump(data, handle)
    try:
        return _original_read_config(Path(handle.name))
    finally:
        os.unlink(handle.name)


# ------------------------------------------------------------------------------------------------ 2. world model
_original_init = mpc.WorldContext.__init__
CHECKPOINT = "pretrain_best.pt"


def _world_init(self, run: Path, config, device: str = "cpu"):
    path = Path(run) / "checkpoints" / CHECKPOINT
    meta = torch.load(path, map_location="cpu", weights_only=False)
    os.environ["WM_HISTORY"] = str(int(meta["history"]))        # for the prober window loader (4.)
    first = (meta.get("config", {}).get("data") or {}).get("first_anchor")
    if first is None:
        os.environ.pop("WM_FIRST_ANCHOR", None)
    else:
        os.environ["WM_FIRST_ANCHOR"] = str(int(first))
    planner_json = Path(run).parent / "planner.json"
    INFO["A_median"] = json.loads(planner_json.read_text())["A_median"] if planner_json.exists() else None
    if "encoder" not in meta["config"]["model"]:
        return _original_init(self, run, config, device)
    # Same steps as WorldContext.__init__ in mpc.py, with this repository's model class and the channel names.
    self.path, self.meta, self.device = path, meta, torch.device(device)
    self.names = list(meta["observation_names"])
    self.action_names = list(meta["action_names"])
    if self.action_names != mpc.ACTION_NAMES:
        raise ValueError("MPC requires a body-rate/thrust JEPA checkpoint")
    self.history = int(meta["history"])
    self.model = wm_model.LatentWorldModel(len(self.names), 7, meta["config"]["model"], self.history,
                                           observation_names=self.names, action_names=self.action_names)
    self.model.load_state_dict(meta["model"])
    self.model.to(self.device).eval().requires_grad_(False)
    self.stats = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device)
                  for k, v in meta["normalizer"].items() if k.startswith(("observation_", "action_"))}
    self.age_columns = [i for i, n in enumerate(self.names) if n.endswith("_sample_age_s")]
    self.stats["observation_std"] = self.stats["observation_std"].clone()
    self.stats["observation_std"][self.age_columns] = \
        self.stats["observation_std"][self.age_columns].clamp_min(config.age_std_floor_s)
    self.origin = {"path": str(path.resolve()), "sha256": mpc.sha256(path), "step": meta["step"],
                   "age_std_floor_s": config.age_std_floor_s, "world_model_code": "wm_exp",
                   "encoder": meta["config"]["model"]["encoder"]["type"]}


# ------------------------------------------------------------------------------- 4. history length (window loader)
PRO_WINDOWS = mpc._wholebody_windows
_source = inspect.getsource(mpc._wholebody_windows)
for _old, _new in [
    ("    H = 40\n", "    H = int(os.environ.get('WM_HISTORY', '40'))\n    F = int(os.environ.get('WM_FIRST_ANCHOR', H))\n"),
    ("anchors = list(range(H, rows - horizon, stride))", "anchors = list(range(F, rows - horizon, stride))"),
    ("if H <= r <= rows - horizon", "if F <= r <= rows - horizon"),
    ("obs[history[:, None] + np.arange(-H + 1, 1)]", "obs[np.maximum(history[:, None] + np.arange(-H + 1, 1), 0)]"),
    ("actions[history[:, None] + np.arange(-H, 0)]", "actions[np.maximum(history[:, None] + np.arange(-H, 0), 0)]"),
]:
    if _source.count(_old) != 1:
        raise RuntimeError(f"wm_planner: mpc._wholebody_windows changed ({_old!r}); re-check the history patch")
    _source = _source.replace(_old, _new)
_namespace = dict(vars(mpc))
_namespace["os"] = os
exec(compile(_source, mpc.__file__, "exec"), _namespace)
_windows = _namespace["_wholebody_windows"]


def _wholebody_windows_retry(task):
    """Per-episode window loader (model's history) with retries: a shared file system can briefly report
    existing archives as missing under load. Runs in the loader's spawned workers too (they re-import this file)."""
    import time
    for attempt in range(6):
        try:
            return _windows(task)
        except OSError as error:
            if attempt == 5:
                raise
            print(f"wm_planner: {error.__class__.__name__} on {task[0]}, retry {attempt + 1}/5", file=sys.stderr, flush=True)
            time.sleep(10 * (attempt + 1))


_original_prepare = mpc.MPC.prepare


def _prepare(self, state, observations, past_actions, reference, encode=True):
    observations, past_actions = pad_history(self.world.history, observations, past_actions)
    return _original_prepare(self, state, observations, past_actions, reference, encode)


_original_make_planner = mpc.make_planner


def _make_planner(model, checkpoint, world, config, sheet, device):
    made = _original_make_planner(model, checkpoint, world, config, sheet, device)
    planner = made[0] if isinstance(made, tuple) else made
    plan = planner.plan

    def padded_plan(state, observations, past_actions, *args, **kwargs):
        observations, past_actions = pad_history(world.history, observations, past_actions)
        return plan(state, observations, past_actions, *args, **kwargs)
    planner.plan = padded_plan
    return made


mpc.read_config = _read_config
mpc.WorldContext.__init__ = _world_init
mpc._wholebody_windows = _wholebody_windows_retry
mpc.MPC.prepare = _prepare
mpc.make_planner = _make_planner

# -------------------------------------------------------------------------------------------- 5. compiled pass
import fast_learned  # noqa: E402  (base repository)

fast_parts = _load("fast_learned_parts", HERE / "fast_learned_parts.py")
fast_learned.FastLearnedPass = fast_parts.FastLearnedDispatch   # base pass for TCN models, fast_learned_parts for the others

# ------------------------------------------------------------------------------------- 6. planner response G
import mpc_acados  # noqa: E402  (base repository)

OFF = mpc_acados.OFFSET
STATE = {"gain": None}
_original_plan = mpc_acados.AcadosWholeBodyMPC.plan


def _plan(self, state, observations, past_actions, reference, now=None):
    if not getattr(self, "_wm_tau_set", False):
        tau0 = np.asarray(self.constant[OFF["tau"]], dtype=np.float64).copy()
        INFO["tau_model"] = tau0.tolist()
        if SETTINGS.get("response_G") is not None:
            if INFO["A_median"] is None:
                raise ValueError("wm_planner.response_G needs planner.json (A_median) next to the run's jepa/ folder")
            G, A = np.asarray(SETTINGS["response_G"], float), np.asarray(INFO["A_median"], float)
            if np.any(G - A <= 1.0):
                raise ValueError(f"response_G {G.tolist()} must exceed the model's median A {A.tolist()} by > 1/s")
            tau = 1.0 / (G - A)
            self.constant[OFF["tau"]] = np.asarray(tau, dtype=np.asarray(self.constant).dtype)
            if SETTINGS.get("compensation", "consistent") == "consistent":
                STATE["gain"] = 1.0 / tau0 - 1.0 / np.asarray(self.constant[OFF["tau"]], dtype=np.float64)
        INFO["tau_planner"] = [float(x) for x in np.asarray(self.constant[OFF["tau"]])]
        print(f"wm_planner: planner tau {INFO['tau_planner']} (model {INFO['tau_model']}, "
              f"response_G {SETTINGS.get('response_G')}, A_median {INFO['A_median']})", file=sys.stderr, flush=True)
        self._wm_tau_set = True
    INFO["plans"] += 1
    return _original_plan(self, state, observations, past_actions, reference, now=now)


_original_learned_pass = mpc_acados.AcadosWholeBodyMPC.learned_pass


def _learned_pass(self, obs, past, state, plan, previous, z0=None):
    used, states = _original_learned_pass(self, obs, past, state, plan, previous, z0)
    if STATE["gain"] is None:
        return used, states
    st, pl, pv = (torch.as_tensor(x).to(used.device, torch.float64) for x in (state, plan, previous))
    w = torch.cat((st[None, 10:13], states.to(torch.float64)[:-1, 10:13]))      # rate at the start of each tick
    held = torch.cat((pv[None, 0:3], pl[:-1, 0:3]))                              # rate command acting in each tick
    shift = torch.as_tensor(STATE["gain"], dtype=torch.float64, device=used.device) * (held - w)
    used = used.clone()
    used[:, 15:18] = (used[:, 15:18].to(torch.float64) + shift).to(used.dtype)
    INFO["passes"] += 1
    return used, states


mpc_acados.AcadosWholeBodyMPC.plan = _plan
mpc_acados.AcadosWholeBodyMPC.learned_pass = _learned_pass


@atexit.register
def _save():
    argv = sys.argv
    if "--sim-dir" in argv and INFO["plans"]:
        d = Path(argv[argv.index("--sim-dir") + 1])
        d.mkdir(parents=True, exist_ok=True)
        (d / "wm_planner.json").write_text(json.dumps(INFO, indent=1) + "\n")


def _profile(argv):
    """The base planner profiler (onboard/profile_planner.py in the repository, profile_planner.py in an onboard package) with
    this file's patches installed, so it times this repository's models."""
    import runpy
    script = next((p for p in (PRO / "profile_planner.py", PRO / "onboard/profile_planner.py") if p.exists()), None)
    if script is None:
        sys.exit("wm_planner: profile_planner.py not found")
    sys.argv = [str(script), *argv]
    runpy.run_path(str(script), run_name="__main__")
    return 0


def _run(argv):
    """Run another base-repository script (path relative to the base repository, or absolute) with this file's
    patches installed, so scripts that read flight configs or load world models accept this repository's.
    Child processes that the script starts with ``sys.executable`` (the Gazebo MPC server among them) go through
    ``onboard/wm_python``, so they use this repository's model and configs as well."""
    import runpy
    if not argv:
        sys.exit("wm_planner: run needs a script")
    script = Path(argv[0]) if Path(argv[0]).is_absolute() else PRO / argv[0]
    if not script.exists():
        sys.exit(f"wm_planner: {script} not found")
    os.environ.setdefault("WM_PYTHON", sys.executable)
    sys.executable = str(REPO / "onboard" / "wm_python")
    sys.argv = [str(script), *argv[1:]]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["profile"]:
        sys.exit(_profile(sys.argv[2:]))
    if sys.argv[1:2] == ["run"]:
        sys.exit(_run(sys.argv[2:]))
    sys.exit(mpc.main(sys.argv[1:]))
