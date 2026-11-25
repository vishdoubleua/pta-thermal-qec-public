"""Pauli-prior decoder for the repetition codes: PyMatching on the detector error model of the
PTA-noise version of the same scheduled circuit (Stim builds the model only; it never produces data).
Edge weights come from the PTA Pauli probabilities of every circuit location."""
from __future__ import annotations

import numpy as np
import pymatching

from .events import Features
from .stim_circuit import pta_stim_circuit


class MatchingDecoder:
    name = "pauli-prior (PyMatching, PTA DEM)"

    def __init__(self, cc, lam: float, noise_mode: str = "all_ops", t2_over_t1: float = 1.0,
                 jit_1q: bool = True, stabs: str = "relevant"):
        self.stabs = stabs
        self.circuit, self.rec_clbit = pta_stim_circuit(cc, lam, noise_mode, t2_over_t1, jit_1q, stabs)
        try:
            self.dem = self.circuit.detector_error_model(decompose_errors=False)
            self.matching = pymatching.Matching.from_detector_error_model(self.dem)
        except Exception:                          # non-graphlike errors: let Stim decompose them
            self.dem = self.circuit.detector_error_model(decompose_errors=True)
            self.matching = pymatching.Matching.from_detector_error_model(self.dem)
        self.n_det = self.dem.num_detectors

    def predict(self, feats: Features):
        """Returns (flip, info): flip[s] = 1 if the decoder says the raw logical readout is wrong."""
        assert feats.stabs == self.stabs and feats.n_det == self.n_det, "feature/decoder detector mismatch"
        pred = self.matching.decode_batch(feats.events.astype(np.uint8))
        return pred.reshape(feats.shots, -1)[:, 0].astype(np.uint8), {"fallback_fraction": 0.0}
