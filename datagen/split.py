"""Save deterministic train/validation/test episode lists for JEPA and its probers."""

import argparse
import json
from pathlib import Path

from JEPA.config import load_config
from JEPA.data import assign_splits, discover_episodes
from JEPA.splits import SPLITS, split_document
from JEPA.utils import atomic_write_json, resolve_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/jepa.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fractions", type=float, nargs=3, metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.set)["data"]
    fractions = args.fractions or config["split"]["fractions"]
    if any(not 0 < value < 1 for value in fractions) or abs(sum(fractions) - 1) > 1e-8:
        parser.error("Three positive fractions summing to one are required")
    if config.get("heldout_runs") or config.get("quality_windows"):
        parser.error("Use whole-episode splitting without heldout_runs or quality_windows")
    seed = args.seed if args.seed is not None else config["split"]["seed"]
    entries = discover_episodes(config)
    splits = assign_splits(entries, fractions, seed)
    if any(not splits[name] for name in SPLITS):
        parser.error("Too few independent domain/reference groups; generate more trajectories")
    document = split_document(entries, splits, fractions, seed)
    output = args.output or resolve_path(config.get("split_file") or "data/splits.json")
    if output.exists() and json.loads(output.read_text()) != document:
        parser.error(f"{output} already contains a different split; use a new --output")
    atomic_write_json(document, output)
    print(f"Saved {output}: " + ", ".join(f"{name}={len(splits[name])}" for name in SPLITS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
