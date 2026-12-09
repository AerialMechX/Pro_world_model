"""Persist whole-episode splits without separating shared domains or references."""

import hashlib
import json

SPLITS = ("train", "val", "test")


def episode_key(entry):
    return f"{entry['run_fingerprint']}/{entry['trajectory_id']}"


def dataset_digest(entries):
    keys = sorted(episode_key(entry) for entry in entries)
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate episodes in the configured datasets")
    return hashlib.sha256(json.dumps(keys).encode()).hexdigest()


def validate_splits(entries, splits):
    if set(splits) != set(SPLITS):
        raise ValueError("Expected train, val and test splits")
    flat = [index for name in SPLITS for index in splits[name]]
    if sorted(flat) != list(range(len(entries))):
        raise ValueError("Every episode must appear in exactly one split")
    for field in ("domain_group_id", "reference_group_id"):
        owners = {}
        for name in SPLITS:
            for index in splits[name]:
                group = entries[index][field]
                if owners.setdefault(group, name) != name:
                    raise ValueError(f"{field} leaks between dataset splits: {group}")


def split_document(entries, splits, fractions, seed):
    validate_splits(entries, splits)
    return {
        "version": 1,
        "dataset_sha256": dataset_digest(entries),
        "fractions": list(fractions),
        "seed": seed,
        "splits": {name: [episode_key(entries[i]) for i in splits[name]] for name in SPLITS},
    }


def load_splits(entries, path):
    document = json.loads(path.read_text())
    if document.get("version") != 1 or document.get("dataset_sha256") != dataset_digest(entries):
        raise ValueError("Split file does not match the selected dataset; regenerate the split")
    lookup = {episode_key(entry): i for i, entry in enumerate(entries)}
    try:
        splits = {name: [lookup[key] for key in document["splits"][name]] for name in SPLITS}
    except KeyError as error:
        raise ValueError(f"Invalid split entry: {error}") from error
    validate_splits(entries, splits)
    return splits
