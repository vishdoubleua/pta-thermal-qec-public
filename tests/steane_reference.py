"""Shared fixtures for the slow Steane-vs-exact tests: exact references and cached Aer samples.

Steane |0_L>, lambda = 1e-3, all_ops, exact channel, T2/T1 in {1.0, 0.5, 1.5}.
 * reference_diag(ratio)     exact 2^13 Z-diagonal of the final state (7 data qubits + 6 retired ancillas)
 * reference_readout(ratio)  its 128-outcome data-readout marginal
 * reference_cells(ratio)    its coarse-graining into 1024 cells
 * samples(ratio, form)      2e5 Aer shots, simulated once and cached (fixed seeds -> identical bits every time)

Cell = (last-round syndrome, 6 bits) + (data Z-check parities, 3 bits) << 6 + (logical bit = parity of all
7 data bits) << 9. The last-round ancillas' outcomes and the data readout have a joint distribution that is
exactly the Z-diagonal of the final state, because no operation acts on an ancilla after its final measurement.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from src import scheduler as S, simulator as M
from src.codes import build_code
from tests import exact_dm

LAM = 1e-3
SHOTS = 200_000
RATIOS = (1.0, 0.5, 1.5)
FORMS = ("auto", "kraus")
N_CELLS = 1024


def steane_nc(ratio, form="auto"):
    cc = build_code("steane", "0")
    return cc, S.build_noisy_circuit(cc, LAM, "exact", "all_ops", ratio, form=form)


def reference_diag(ratio):
    cc, nc = steane_nc(ratio)
    return exact_dm.cached_final_diagonal(nc.circuit, "exact", ratio)


def reference_readout(ratio):
    cc, nc = steane_nc(ratio)
    return exact_dm.marginal_from_diagonal(reference_diag(ratio), cc.n_qubits, list(range(cc.n_data)))


def cell_index(cc, syn_last, data):
    """syn_last (..., 6) and data (..., 7) uint arrays -> cell index in [0, 1024)."""
    syn_last, data = np.asarray(syn_last, np.int64), np.asarray(data, np.int64)
    s = (syn_last << np.arange(cc.n_anc)).sum(-1)
    z = sum((data[..., list(cc.stabilizers[j].support)].sum(-1) % 2) << k for k, j in enumerate(cc.final_check_stabs))
    lg = data[..., list(cc.logical_support)].sum(-1) % 2
    return s | (z << cc.n_anc) | (lg << (cc.n_anc + len(cc.final_check_stabs)))


def reference_cells(ratio):
    cc, _ = steane_nc(ratio)
    diag = reference_diag(ratio)
    n = cc.n_qubits
    basis = np.arange(1 << n)
    qubit_bit = lambda q: (basis >> (n - 1 - q)) & 1                    # qubit 0 = most significant bit
    data = np.stack([qubit_bit(q) for q in range(cc.n_data)], axis=1)
    syn = np.stack([qubit_bit(cc.ancilla(j)) for j in range(cc.n_anc)], axis=1)
    cells = np.zeros(N_CELLS)
    np.add.at(cells, cell_index(cc, syn, data), diag)
    return cells


def cells_from_bits(cc, bits):
    syn, data = cc.split(bits)
    return np.bincount(cell_index(cc, syn[:, -1, :], data), minlength=N_CELLS)


# ------------------------------------------------------------------ cached samples
SAMPLE_DIR = exact_dm.CACHE_DIR / "steane_samples"


def _source_hash():
    h = hashlib.sha256()
    root = Path(M.__file__).parent
    for f in [root / "scheduler.py", root / "simulator.py", root / "noise.py", root / "codes" / "base.py",
              root / "codes" / "steane.py"]:                       # everything that shapes the Steane circuit
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def sample_seed(ratio, form):
    return M.batch_seed(f"exactdm-steane-{ratio}-{form}", 0)


def samples(ratio, form):
    """2e5 Aer shots (uint8 bits, shots x n_clbits), cached on disk; identical to a fresh run."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    path = SAMPLE_DIR / f"{ratio}_{form}_{_source_hash()}.npy"
    if path.exists():
        return np.unpackbits(np.load(path), axis=1)[:, :25]
    cc, nc = steane_nc(ratio, form)
    bits = M.simulate(nc, SHOTS, sample_seed(ratio, form))
    np.save(path, np.packbits(bits, axis=1))
    return bits
