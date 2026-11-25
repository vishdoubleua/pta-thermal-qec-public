"""Lookup-table decoders: syndrome-history key -> majority label, with explicit fallbacks."""
from __future__ import annotations

import numpy as np

from .events import Features, is_train_role


class LookupTable:
    """history -> majority of y over the training shots with that history.

    A history is 'decided' if it was seen and the majority is strict. Unseen histories and exact ties are
    undecided and go to the fallback decoder.
    """

    def __init__(self):
        self.keys = np.zeros(0, dtype=np.int64)
        self.n1 = np.zeros(0, dtype=np.int64)
        self.n = np.zeros(0, dtype=np.int64)
        self.n_train = 0

    def fit(self, feats: Features) -> "LookupTable":
        if not is_train_role(feats.role):
            raise ValueError("a lookup table may only be trained on role='train' data")
        uniq, inv = np.unique(feats.key, return_inverse=True)
        self.keys = uniq
        self.n = np.bincount(inv).astype(np.int64)
        self.n1 = np.bincount(inv, weights=feats.y.astype(float)).astype(np.int64)
        self.n_train = feats.shots
        return self

    @property
    def n_histories(self) -> int:
        return len(self.keys)

    def lookup(self, key: np.ndarray):
        """-> (flip uint8, decided bool)"""
        if len(self.keys) == 0:
            return np.zeros(len(key), dtype=np.uint8), np.zeros(len(key), dtype=bool)
        idx = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        seen = self.keys[idx] == key
        n1, n0 = self.n1[idx], self.n[idx] - self.n1[idx]
        decided = seen & (n1 != n0)
        return (n1 > n0).astype(np.uint8), decided


class TableDecoder:
    """Table with a fallback decoder (anything with .predict(feats) -> (flip, info))."""

    def __init__(self, table: LookupTable, fallback, name: str):
        self.table, self.fallback, self.name = table, fallback, name

    def predict(self, feats: Features):
        flip, decided = self.table.lookup(feats.key)
        flip = flip.copy()
        info = {"fallback_fraction": float((~decided).mean()), "n_train": self.table.n_train,
                "n_histories": self.table.n_histories}
        if (~decided).any():
            sub = _subset(feats, ~decided)
            fb_flip, fb_info = self.fallback.predict(sub)
            flip[~decided] = fb_flip
            info["fallback_info"] = fb_info
            info["fallback_to_next_fraction_of_shots"] = float((~decided).mean() * fb_info["fallback_fraction"])
        return flip, info


class TextbookSteane:
    """Training-free Steane decoder: Hamming-correct the final data readout. A non-zero final data syndrome
    means one qubit is flipped by the correction, which flips the all-qubit parity exactly once."""
    name = "textbook (final-readout Hamming)"

    def predict(self, feats: Features):
        return (feats.final_syn != 0).astype(np.uint8), {"fallback_fraction": 0.0}


def _subset(feats: Features, mask: np.ndarray) -> Features:
    return Features(feats.events[mask], feats.key[mask], feats.final_syn[mask], feats.y[mask], feats.role,
                    feats.intervals, feats.n_det, feats.stabs, feats.sim_wall_s)
