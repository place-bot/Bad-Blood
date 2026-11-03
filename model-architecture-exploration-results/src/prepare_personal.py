"""Isolate one person's chronological 80/20 split before any fitting."""
import argparse
from pathlib import Path

import numpy as np

from personalize import inputs
from rolling_core import rolling_folds


def split_person(data, modality):
    x = inputs(data['x'], modality)
    y = np.asarray(data['y'], np.float32)
    start, end = np.asarray(data['start'], float), np.asarray(data['end'], float)
    if (y.shape != (len(x), 2) or start.shape != (len(x),) or end.shape != start.shape
            or not np.isfinite(y).all() or np.any(y[:, 0] <= y[:, 1])
            or not np.isfinite(start).all() or not np.isfinite(end).all()
            or not np.all(np.diff(start) > 0) or not np.allclose(end-start, 10)):
        raise ValueError('Supply one ordered recording, valid mmHg labels and ten-second windows')
    cut = int(.8*len(x))
    if cut < 1 or cut == len(x):
        raise ValueError('Insufficient personal data')
    support = np.arange(cut)
    query = np.arange(cut, len(x))
    query = query[start[query] >= end[support[-1]] + 10 - 1e-6]
    if not len(query):
        raise ValueError('No test rows survive the temporal guard')
    rolling_folds(start[support], end[support])
    return x, y, start, end, support, query


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--person', required=True)
    p.add_argument('--modality', choices=('ppg','dual'), required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    x,y,start,end,s,q = split_person(np.load(a.input, allow_pickle=False), a.modality)
    a.output.mkdir(parents=True, exist_ok=False)
    np.savez(a.output/'development.npz', x=x[s], y=y[s], start=start[s], end=end[s], original_indices=s)
    np.save(a.output/'test_x.npy', x[q])
    np.save(a.output/'test_y.npy', y[q])
    np.save(a.output/'test_subjects.npy', np.repeat(a.person, len(q)))
    np.save(a.output/'test_original_indices.npy', q)
    print(f'{len(s)} development windows; {len(q)} guarded test windows')


if __name__ == '__main__':
    main()
