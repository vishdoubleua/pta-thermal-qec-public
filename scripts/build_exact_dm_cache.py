"""Precompute the exact 13-qubit references (and optionally the Aer samples) used by the slow Steane tests.

    python scripts/build_exact_dm_cache.py [--jobs 3]          # exact diagonals, one process per T2/T1
    python scripts/build_exact_dm_cache.py --samples            # the six 2e5-shot Aer samples (all cores)

A diagonal takes ~7 minutes and 1-2 GB of RAM per T2/T1 value; samples take ~40 minutes in total. Results
are cached in tests/.exact_dm_cache keyed by hashes of the circuit and of the relevant sources.
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def build_diag(ratio: float):
    from tests import steane_reference as R
    t = time.time()
    d = R.reference_diag(ratio)
    return ratio, time.time() - t, float(d.sum())


def build_samples():
    from tests import steane_reference as R
    for ratio in R.RATIOS:
        for form in R.FORMS:
            t = time.time()
            bits = R.samples(ratio, form)
            print(f"samples T2/T1={ratio} form={form}: {bits.shape} in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--samples", action="store_true")
    args = ap.parse_args()
    if args.samples:
        build_samples()
    else:
        from tests import steane_reference as R
        with Pool(args.jobs) as pool:
            for ratio, secs, total in pool.imap_unordered(build_diag, R.RATIOS):
                print(f"T2/T1={ratio}: {secs:.0f}s, sum={total:.12f}", flush=True)
