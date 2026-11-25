"""Detection events and shot features shared by all decoders.

For the stabilisers a decoder looks at (`stabs`):
  'relevant' (default): those of the readout-basis kind (the only ones that can reveal logical flips:
                        Z-type for Z-readout states, X-type for X-readout states). All repetition-code
                        stabilisers are relevant; for Steane it is 3 of 6.
  'all':                every stabiliser in every round (final data checks still exist only for the relevant kind).

Detection events, ordered round-major, then the final data syndrome:
  D[0][k] = s[0][k]                         (the prepared state is a +1 eigenstate: expected syndrome 0)
  D[r][k] = s[r][k] xor s[r-1][k]           r = 1 .. R-1
  F[k]    = (parity of data readout over stabiliser k's support) xor s[R-1][k]     k relevant
Label y = (parity of ALL data readout bits over the logical support) xor expected_logical: 1 means the raw
logical readout is wrong, so a decoder predicts f in {0, 1} and fails on a shot iff y xor f = 1, i.e. the
corrected logical value (raw parity corrected using the decoded flip) differs from the prepared state.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..codes.base import CodeCircuit


@dataclass
class Features:
    events: np.ndarray            # (shots, n_det) uint8 detection events
    key: np.ndarray               # (shots,) int64: bit k = event k (the syndrome-history key)
    final_syn: np.ndarray         # (shots,) int64: raw final data-check syndrome (bit j = j-th relevant check)
    y: np.ndarray                 # (shots,) uint8 label, see module docstring
    role: str = "test"            # 'train' | 'test' (seed discipline, see data.py)
    intervals: list = field(default_factory=list)   # [(seed, seed + shots)] of the batches it came from
    n_det: int = 0
    stabs: str = "relevant"
    sim_wall_s: float = 0.0       # summed Aer wall time of the batches behind these shots

    @property
    def shots(self) -> int:
        return self.events.shape[0]


def is_train_role(role: str) -> bool:
    """'train', 'train2', ...: every training seed role (a second training seed uses role='train2')."""
    return role.startswith("train")


def detector_stabs(cc: CodeCircuit, stabs: str = "relevant") -> list[int]:
    if stabs == "relevant":
        return list(cc.final_check_stabs)
    if stabs == "all":
        return list(range(cc.n_anc))
    raise ValueError(f"unknown stabs {stabs!r}")


def features(cc: CodeCircuit, bits: np.ndarray, stabs: str = "relevant", role: str = "test",
             intervals=(), sim_wall_s: float = 0.0) -> Features:
    syn, data = cc.split(bits)
    syn, data = syn.astype(np.uint8), data.astype(np.uint8)
    S = detector_stabs(cc, stabs)
    cols = []
    for r in range(cc.rounds):
        for k in S:
            cols.append(syn[:, r, k] if r == 0 else syn[:, r, k] ^ syn[:, r - 1, k])
    final_bits = []
    for k in cc.final_check_stabs:
        raw = data[:, list(cc.stabilizers[k].support)].sum(axis=1).astype(np.uint8) & 1
        final_bits.append(raw)
        cols.append(raw ^ syn[:, cc.rounds - 1, k])
    events = np.stack(cols, axis=1).astype(np.uint8)
    if events.shape[1] > 62:
        raise ValueError("history too long for an int64 key")
    key = (events.astype(np.int64) << np.arange(events.shape[1], dtype=np.int64)).sum(axis=1)
    final_syn = (np.stack(final_bits, axis=1).astype(np.int64) << np.arange(len(final_bits))).sum(axis=1)
    y = ((data[:, list(cc.logical_support)].sum(axis=1) & 1) ^ cc.expected_logical).astype(np.uint8)
    return Features(events, key, final_syn, y, role, list(intervals), events.shape[1], stabs, sim_wall_s)


def failures(feats: Features, flip: np.ndarray) -> np.ndarray:
    """Logical failure per shot: corrected logical value != prepared state, i.e. y xor flip."""
    return (feats.y ^ np.asarray(flip, dtype=np.uint8)).astype(bool)
