"""Longer history: the TCN + anchor model with a 125-step (1.25 s) history instead of 40.

Same networks as tcn_anchor.py; only the data window changes (``data.history: 125``). Training windows start at row
40 (``data.first_anchor: 40``) and rows before the episode start repeat the first row
(``data.pad_short_branch_history``), so the model also learns from short, padded histories. ``pad_history`` pads
short histories the same way at run time (used by onboard/wm_planner.py, which also runs the prober window loader
with this history length).
"""

from __future__ import annotations

import numpy as np

__all__ = ["RECIPES", "pad_history"]

# Training recipe: overrides of config/train/base.yaml.
RECIPES = {
    "longer_history": {"overrides": {"model.anchor_head": True, "pretrain.state_anchor.weight": 0.1,
                                     "data.history": 125, "data.first_anchor": 40,
                                     "data.pad_short_branch_history": True},
                       "seeds": [0, 1, 2],
                       "about": "TCN + anchor 0.1 with a 125-step history"},
}


def pad_history(history: int, observations, past_actions):
    """Pad histories shorter than ``history`` rows in front with their first row (as training does)."""
    def pad(rows):
        rows = np.asarray(rows)
        if 0 < len(rows) < history:
            rows = np.concatenate((np.repeat(rows[:1], history - len(rows), axis=0), rows))
        return rows
    return pad(observations), pad(past_actions)
