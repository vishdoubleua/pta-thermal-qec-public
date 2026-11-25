"""Simulating (or loading) training/test shots, and the seed discipline between them.

Training and test data differ in RunConfig.role, which is part of the config hash and therefore of every
batch seed. On top of that, every Features object records the seed intervals [seed, seed + shots) it came
from (Aer seeds shot i with seed + i) and `assert_no_overlap` checks that no training interval touches a test
interval. Tables refuse non-training data in `fit`, and evaluation helpers refuse training data.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import simulator
from ..stats import wilson  # noqa: F401  (re-exported for the decoder scripts)
from ..codes import build_code
from .events import Features, features, is_train_role


def sample_features(rc: simulator.RunConfig, shots: int, batch_size: int = 10_000, stabs: str = "relevant",
                    out_dir: Path | str | None = simulator.RAW_DIR, backend=None, first_batch: int = 0) -> Features:
    """`shots` shots of `rc` in whole batches (batch_size each, seeds from (config hash, batch index)), reusing
    batches already saved in `out_dir` (the run is deterministic, so a saved batch equals a fresh one). The
    result is truncated to `shots`. out_dir=None: simulate in memory only."""
    cc, _ = simulator.prepare(rc)
    n_batches = math.ceil(shots / batch_size)
    parts, intervals, wall = [], [], 0.0
    for b in range(first_batch, first_batch + n_batches):
        path = simulator.batch_path(out_dir, rc, b) if out_dir is not None else None
        if path is not None and path.exists():
            batch = simulator.load_batch(path)
            assert batch.rc == rc and batch.shots == batch_size
        else:
            batch = simulator.run_batch(rc, b, batch_size, backend)
            if path is not None:
                simulator.save_batch(path, batch)
        parts.append(batch.bits)
        wall += batch.wall_time
        intervals.append((batch.seed, batch.seed + batch.shots))
    bits = np.concatenate(parts)[:shots]
    return features(cc, bits, stabs, rc.role, intervals, wall)


def assert_no_overlap(train: list[Features], test: list[Features]) -> None:
    """No seed interval of any training set may intersect any test interval (nor may roles be mixed up)."""
    assert all(is_train_role(f.role) for f in train), "training features must have a train role"
    assert all(f.role == "test" for f in test), "test features must have role='test'"
    tr = sorted({iv for f in train for iv in f.intervals})      # the same batch seen through two feature views
    te = sorted({iv for f in test for iv in f.intervals})       # is one batch, not an overlap
    for a0, a1 in tr:
        for b0, b1 in te:
            if a0 < b1 and b0 < a1:
                raise AssertionError(f"training seeds [{a0}, {a1}) overlap test seeds [{b0}, {b1})")
    for (a0, a1), (b0, b1) in zip(tr, tr[1:]):
        assert a1 <= b0, "overlapping training batches"
    for (a0, a1), (b0, b1) in zip(te, te[1:]):
        assert a1 <= b0, "overlapping test batches"


def assert_disjoint(*groups: list[Features]) -> None:
    """Every seed interval of every feature set in every group is disjoint from all others (identical intervals, i.e.
    the same batch seen through two views, are the same batch). Used to check train / train2 / test together."""
    ivs = sorted({iv for g in groups for f in g for iv in f.intervals})
    for (a0, a1), (b0, b1) in zip(ivs, ivs[1:]):
        if a1 > b0:
            raise AssertionError(f"seed intervals [{a0}, {a1}) and [{b0}, {b1}) overlap")
