"""Stim version of the scheduled PTA circuit -- used ONLY to build the matching decoder's detector error
model (and in tests to check the translation); all experiment data come from Aer.

The translation follows the scheduled circuit instruction by instruction: h/x/y/z/cx -> H/X/Y/Z/CX,
measure(+reset) -> M / MR, every inserted channel -> PAULI_CHANNEL_1(p_x, p_y, p_z) with the PTA
probabilities of that placement's duration (so placement is identical to the Aer circuit by construction).
Detectors and the observable use exactly the definitions of src/decoders/events.py.
"""
from __future__ import annotations

import numpy as np
import stim

from .. import noise, scheduler
from ..codes.base import CodeCircuit
from .events import detector_stabs


def pta_stim_circuit(cc: CodeCircuit, lam: float, noise_mode: str = "all_ops", t2_over_t1: float = 1.0,
                     jit_1q: bool = True, stabs: str = "relevant"):
    """Returns (stim.Circuit with DETECTOR / OBSERVABLE_INCLUDE, rec_clbit) where rec_clbit[m] is the
    CodeCircuit clbit written by Stim measurement record m."""
    nc = scheduler.build_noisy_circuit(cc, lam, "pta", noise_mode, t2_over_t1, jit_1q)
    qc = nc.circuit
    circuit = stim.Circuit()
    rec_clbit: list[int] = []
    placements = iter(nc.placements)
    data = list(qc.data)
    i = 0
    while i < len(data):
        inst = data[i]
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name == "barrier":
            pass
        elif name in ("quantum_channel", "qerror_loc"):
            pl = next(placements)
            assert pl.qubit == qs[0] and abs(float(inst.operation.label.split("|")[4]) - pl.tau) <= 1e-8 * pl.tau
            p = noise.pta_probs(pl.tau, 1.0, t2_over_t1)
            circuit.append("PAULI_CHANNEL_1", qs, [max(p["X"], 0.0), max(p["Y"], 0.0), max(p["Z"], 0.0)])
        elif name in ("h", "x", "y", "z"):
            circuit.append(name.upper(), qs)
        elif name == "cx":
            circuit.append("CX", qs)
        elif name == "measure":
            rec_clbit.append(qc.find_bit(inst.clbits[0]).index)
            nxt = data[i + 1] if i + 1 < len(data) else None
            if nxt is not None and nxt.operation.name == "reset" and qc.find_bit(nxt.qubits[0]).index == qs[0]:
                circuit.append("MR", qs)
                i += 1
            else:
                circuit.append("M", qs)
        else:
            raise ValueError(f"cannot translate {name!r}")
        i += 1
    assert next(placements, None) is None, "unused placements"
    total = len(rec_clbit)
    rec_of = {c: m for m, c in enumerate(rec_clbit)}
    rec = lambda clbit: stim.target_rec(rec_of[clbit] - total)
    S = detector_stabs(cc, stabs)
    for r in range(cc.rounds):
        for k in S:
            targets = [rec(cc.syndrome_bits[r][k])] + ([rec(cc.syndrome_bits[r - 1][k])] if r else [])
            circuit.append("DETECTOR", targets)
    for k in cc.final_check_stabs:
        targets = [rec(cc.data_bits[i]) for i in cc.stabilizers[k].support] + [rec(cc.syndrome_bits[cc.rounds - 1][k])]
        circuit.append("DETECTOR", targets)
    circuit.append("OBSERVABLE_INCLUDE", [rec(cc.data_bits[i]) for i in cc.logical_support], 0)
    return circuit, rec_clbit


def sample_clbits(circuit: stim.Circuit, rec_clbit, shots: int, n_clbits: int, seed: int | None = None) -> np.ndarray:
    """Stim measurement samples rearranged into the CodeCircuit clbit layout (uint8, shots x n_clbits)."""
    sampler = circuit.compile_sampler(seed=seed)
    m = sampler.sample(shots)
    bits = np.zeros((shots, n_clbits), dtype=np.uint8)
    bits[:, rec_clbit] = m
    return bits
