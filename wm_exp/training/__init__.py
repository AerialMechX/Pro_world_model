"""Training of the world-model variants: python -m training.train full --config config/train/<variant>.yaml

The trajectory reader comes from the base repository's ``datagen`` package; the base repository is found through
``PRO_ROOT`` (default: the base repository this folder sits in) and appended to the import path."""

import os as _os
import sys as _sys
from pathlib import Path as _Path

_PRO = _Path(_os.environ.get("PRO_ROOT", _Path(__file__).resolve().parents[2])).resolve()
if (_PRO / "datagen").is_dir() and str(_PRO) not in _sys.path:
    _sys.path.append(str(_PRO))
