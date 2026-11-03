"""Memory-mapped prepared data; no fixed cohort size or machine-specific paths."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path):
    path = Path(path).resolve()
    d = json.loads(path.read_text())
    expected = dict(schema_version=1, sample_rate_hz=125, window_seconds=10,
                    channels=['ECG', 'PPG'], label_columns=['SBP', 'DBP'],
                    label_units='mmHg', representation='filtered_per_window_channel_minmax')
    for key, value in expected.items():
        if d.get(key) != value:
            raise ValueError(f'Manifest {key} must be {value!r}')
    return path, d


class Split:
    """Shards stay on disk; only labels, IDs and row indices live in RAM."""
    def __init__(self, manifest, role, modality, scan=True):
        path, document = read_manifest(manifest)
        self.parts, self.files, ys, ids = [], {}, [], []
        for spec in document['splits'][role]:
            arrays = {}
            for key in ('waves', 'labels', 'subjects', 'indices'):
                if key not in spec:
                    if key == 'indices':
                        continue
                    raise ValueError(f'Missing {key}')
                filename = (path.parent / spec[key]).resolve()
                arrays[key] = np.load(filename, mmap_mode='r', allow_pickle=False)
                self.files[str(filename)] = digest(filename)
            x, y, subject = (arrays[k] for k in ('waves', 'labels', 'subjects'))
            if x.dtype != np.float32 or x.ndim != 3 or x.shape[1:] != (2, 1250):
                raise ValueError('waves must be float32 N x 2 x 1250 (ECG then PPG)')
            if y.shape != (len(x), 2) or subject.shape != (len(x),) or subject.dtype.kind not in 'US':
                raise ValueError('Need N x 2 labels and N canonical string participant IDs')
            rows = np.asarray(arrays.get('indices', np.arange(len(x), dtype=np.int64)))
            if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or not len(rows)
                    or rows.min() < 0 or rows.max() >= len(x) or len(np.unique(rows)) != len(rows)):
                raise ValueError('indices must be nonempty, unique, in-range integers')
            yy = np.asarray(y[rows], dtype=np.float32)
            ss = subject[rows].astype(str)
            if not np.isfinite(yy).all() or np.any(yy[:, 0] <= yy[:, 1]) or np.any(ss == ''):
                raise ValueError('Invalid BP labels or empty participant IDs')
            if scan:
                for begin in range(0, len(rows), 512):
                    block = np.asarray(x[rows[begin:begin+512]])
                    active = block[:, 1:] if modality == 'ppg' else block
                    if (not np.isfinite(block).all() or active.min() < -1e-5
                            or active.max() > 1.00001 or np.any(np.ptp(active, axis=2) < 1e-8)):
                        raise ValueError('Need finite, nonflat active channels scaled to [0,1]')
            self.parts.append((x, rows))
            ys.append(yy)
            ids.append(ss)
        if not self.parts:
            raise ValueError(f'Empty {role} split')
        self.y, self.ids = np.concatenate(ys), np.concatenate(ids)
        self.bounds = np.cumsum([0] + [len(r) for _, r in self.parts])
        self.people, self.inverse = np.unique(self.ids, return_inverse=True)
        self.counts = np.bincount(self.inverse)
        self.sorted_rows = np.argsort(self.inverse, kind='stable')
        self.group_starts = np.r_[0, np.cumsum(self.counts)[:-1]]

    def __len__(self):
        return len(self.y)

    def waves(self, rows):
        rows = np.asarray(rows)
        out = np.empty((len(rows), 2, 1250), dtype=np.float32)
        shard = np.searchsorted(self.bounds[1:], rows, side='right')
        for k in np.unique(shard):
            take = np.flatnonzero(shard == k)
            x, original = self.parts[k]
            out[take] = x[original[rows[take] - self.bounds[k]]]
        return out

    def references(self, seed):
        """Uniform non-self references from the SAME person, O(N) after indexing."""
        if self.counts.min() < 2:
            raise ValueError('Pair-source training requires >=2 rows per participant')
        rng = np.random.default_rng(seed)
        group = self.inverse[self.sorted_rows]
        sizes = self.counts[group]
        starts = self.group_starts[group]
        positions = np.arange(len(self)) - starts
        offsets = rng.integers(1, sizes)
        result = np.empty(len(self), dtype=np.int64)
        result[self.sorted_rows] = self.sorted_rows[starts + (positions + offsets) % sizes]
        return result


def development(manifest, modality):
    parts = {role: Split(manifest, role, modality) for role in ('train', 'validation')}
    if set(parts['train'].people) & set(parts['validation'].people):
        raise ValueError('Participant overlap between train and validation')
    # Refuse duplicate physical rows across shards within the same role.
    for role, part in parts.items():
        _, doc = read_manifest(manifest)
        seen = {}
        for spec, (_, rows) in zip(doc['splits'][role], part.parts):
            key = str((Path(manifest).resolve().parent / spec['waves']).resolve())
            previous = seen.get(key, np.empty(0, dtype=np.int64))
            if np.intersect1d(previous, rows).size:
                raise ValueError('Repeated rows across shards')
            seen[key] = np.concatenate([previous, rows])
    fingerprint = {role: part.files for role, part in parts.items()}
    return parts, fingerprint
