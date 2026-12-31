"""Optional window selections and fixed episode splits from per-episode quality labels (``data.quality_windows``)."""
from __future__ import annotations
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np


def quality_windows(entries, store, data_config):
    if (data_config['history'], data_config['horizon']) != (40, 80):
        raise ValueError('SkyJEPA quality labels require history=40 and horizon=80')
    if data_config.get('quality_windows') != 'dynamics':
        raise ValueError('quality_windows currently supports dynamics only')
    roots, fingerprints = {}, []
    for root in sorted({e['run'] for e in entries}):
        folder = Path(root) / 'quality'
        report_bytes = (folder / 'report.json').read_bytes()
        report = json.loads(report_bytes)
        if not report['passed']:
            raise ValueError(f'quality gate failed for {root}')
        rows = {r['trajectory_id']: r for r in (json.loads(line) for line in (folder / 'manifest.jsonl').read_text().splitlines())}
        roots[root] = (folder, report, rows)
        fingerprints.append(hashlib.sha256(report_bytes + (folder / 'manifest.jsonl').read_bytes()).hexdigest())
    # Each label file is ~1 kB but costs ~60 ms of metadata latency on a parallel filesystem: read every file once, concurrently, then hash and parse the bytes in memory.
    paths = [roots[e['run']][0] / 'windows' / (e['trajectory_id'] + '.npz') for e in entries]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('JEPA_QUALITY_THREADS', '32'))) as pool:
        blobs = list(pool.map(lambda path: path.read_bytes(), paths))
    splits, anchors = {s: [] for s in ('train', 'val', 'test')}, {s: [] for s in ('train', 'val', 'test')}
    branch_segment = len(entries)
    groups = {key: {} for key in ('domain_group_id', 'reference_group_id')}
    for i, entry in enumerate(entries):
        folder, report, rows = roots[entry['run']]
        row = rows[entry['trajectory_id']]
        if report['run_fingerprint'] != entry['run_fingerprint'] or row['run_fingerprint'] != entry['run_fingerprint']:
            raise ValueError('quality labels belong to a different dataset')
        name = row['split']
        for key, seen in groups.items():
            group = entry[key]
            if group in seen and seen[group] != name:
                raise ValueError(f'quality split leakage: {key}')
            seen[group] = name
        splits[name].append(i)
        label_path, blob = paths[i], blobs[i]
        if hashlib.sha256(blob).hexdigest() != row['labels_sha256']:
            raise ValueError(f'quality window labels changed: {label_path}')
        with np.load(io.BytesIO(blob), allow_pickle=False) as labels:
            accepted = labels['anchors'][labels['dynamics']]
            if np.any(accepted < 40) or np.any(accepted + 80 > store.transitions[i]):
                raise ValueError('quality window lies outside its episode')
            anchors[name].extend((i, int(a)) for a in accepted)
            if data_config.get('branches', 'none') != 'none':
                if len(labels['branch_dynamics']) != entry['branches']:
                    raise ValueError('quality branch count differs from archive')
                for b, accepted in enumerate(labels['branch_dynamics']):
                    segment = branch_segment + b
                    if store.parents[segment] != i:
                        raise ValueError('quality branch parent mapping differs from cache')
                    if accepted and (name == 'train' or data_config['branches'] == 'all'):
                        repeats = int(data_config.get('branch_repeat', 1)) if name == 'train' else 1
                        anchors[name].extend([(segment, 40)] * repeats)
                branch_segment += entry['branches']
    anchors = {name: np.asarray(rows, dtype=np.int64).reshape(-1, 2) for name, rows in anchors.items()}
    if not len(anchors['train']):
        raise ValueError('no training windows survived quality filtering')
    return splits, anchors, fingerprints
