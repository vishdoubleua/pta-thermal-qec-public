"""Decoders (revised as recorded in docs/decisions.md).

Both decoders are syndrome-history lookup tables over IDENTICAL features (detection events of the basis-matched
stabilisers + final data syndrome):
  Pauli-prior (PTA-trained table)   vs   learned / noise-aware (exact-trained table)
with symmetric fallbacks for unseen or tied histories:
  Steane            -> TextbookSteane (Hamming decoding of the final readout)
  repetition codes  -> MatchingDecoder (PyMatching on the Stim DEM of the PTA circuit)
and those two fallbacks double as the reference column. The decoder effect is exact-trained vs PTA-trained table.

Failure = corrected logical value (from the parity of all data qubits) != prepared state.
"""
from __future__ import annotations

from .data import assert_disjoint, assert_no_overlap, sample_features, wilson  # noqa: F401
from .events import Features, detector_stabs, failures, features, is_train_role  # noqa: F401
from .matching import MatchingDecoder  # noqa: F401
from .stim_circuit import pta_stim_circuit, sample_clbits  # noqa: F401
from .table import LookupTable, TableDecoder, TextbookSteane  # noqa: F401


def train_table(train_feats: Features) -> LookupTable:
    return LookupTable().fit(train_feats)


def table_decoder(train_feats: Features, fallback, name: str) -> TableDecoder:
    """Lookup table trained on role='train' features, with the given fallback for unseen/tied histories."""
    return TableDecoder(train_table(train_feats), fallback, name)


def reference_decoder(cc, lam: float, noise_mode: str = "all_ops", t2_over_t1: float = 1.0, jit_1q: bool = True):
    """The reference column and the common fallback: PyMatching (repetition codes) / textbook Hamming (Steane)."""
    if cc.name == "steane":
        return TextbookSteane()
    return MatchingDecoder(cc, lam, noise_mode, t2_over_t1, jit_1q)


def make_decoders(cc, lam: float, pta_train: Features, exact_train: Features, noise_mode: str = "all_ops",
                  t2_over_t1: float = 1.0, jit_1q: bool = True, reference=None) -> dict:
    """{'pta_table', 'exact_table', 'reference'}: the two tables share one fallback object."""
    ref = reference if reference is not None else reference_decoder(cc, lam, noise_mode, t2_over_t1, jit_1q)
    return {"pta_table": table_decoder(pta_train, ref, "Pauli-prior (PTA-trained table)"),
            "exact_table": table_decoder(exact_train, ref, "learned (exact-trained table)"),
            "reference": ref}


def logical_error_rate(feats: Features, decoder) -> tuple[int, int, dict]:
    """Evaluate a decoder on TEST data: (failures, shots, info)."""
    if feats.role != "test":
        raise ValueError("decoders are evaluated on role='test' data only")
    flip, info = decoder.predict(feats)
    return int(failures(feats, flip).sum()), feats.shots, info


def failure_bits(feats: Features, decoder):
    """Per-shot failure bits (bool array) of a decoder on TEST data: the quantity every bootstrap in src/stats.py
    resamples. Two decoders evaluated on the same Features give the paired bits of the decoder effect."""
    if feats.role != "test":
        raise ValueError("decoders are evaluated on role='test' data only")
    return failures(feats, decoder.predict(feats)[0])
