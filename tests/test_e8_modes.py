"""E8 noise modes 'data_only' and 'ancilla_only': exact restrictions of 'all_ops', and no change to anything existing."""
import json
from pathlib import Path

import numpy as np
import pytest

from src import classical, config, scheduler, simulator
from src.codes import build_code

import regression_support as rs

GOLDEN = Path(__file__).resolve().parent / "golden_modes_e8.json"
MODES = ("all_ops", "meas_only", "no_final_readout")


def test_existing_hashes_and_circuits_are_unchanged():
    """Golden snapshot taken before the E8 modes existed (all_ops, meas_only, no_final_readout)."""
    golden = json.loads(GOLDEN.read_text())
    now = rs.snapshot(modes=MODES)
    assert now == golden


@pytest.mark.parametrize("code,state", rs.CIRCUIT_CASES)
def test_modes_partition_the_all_ops_placements(code, state):
    cc = build_code(code, state, 3)
    layers = scheduler.layerize(cc, 4e-3)
    full = scheduler.noise_placement(layers, cc.n_qubits, "all_ops")
    data = scheduler.noise_placement(layers, cc.n_qubits, "data_only", n_data=cc.n_data)
    anc = scheduler.noise_placement(layers, cc.n_qubits, "ancilla_only", n_data=cc.n_data)
    assert data == [p for p in full if p.qubit < cc.n_data]
    assert anc == [p for p in full if p.qubit >= cc.n_data]
    assert sorted(data + anc, key=full.index) == full and data and anc


def test_new_modes_are_validated_and_hashed_apart():
    base = dict(code="steane", state="0", lam=4e-3, channel="exact")
    h = {m: simulator.RunConfig(**base, noise_mode=m).hash for m in ("all_ops", "data_only", "ancilla_only")}
    assert len(set(h.values())) == 3
    assert {"data_only", "ancilla_only"} <= config.NOISE_MODES and {"data_only", "ancilla_only"} <= set(scheduler.NOISE_MODES)
    with pytest.raises(ValueError, match="needs n_data"):
        scheduler.noise_placement([], 1, "data_only")


@pytest.mark.parametrize("mode", ["data_only", "ancilla_only"])
def test_noisy_circuit_carries_exactly_the_mode_placements(mode):
    cc = build_code("steane", "1", 3)
    nc = scheduler.build_noisy_circuit(cc, 4e-3, "exact", mode)
    labels = [i.operation.label for i in nc.circuit.data if (i.operation.label or "").startswith("noise|")]
    assert labels == [p.label for p in nc.placements]
    qs = {p.qubit for p in nc.placements}
    assert (qs <= set(range(cc.n_data))) if mode == "data_only" else (qs <= set(range(cc.n_data, cc.n_qubits)))


@pytest.mark.parametrize("mode", ["data_only", "ancilla_only"])
@pytest.mark.parametrize("channel", ["exact", "pta"])
def test_classical_mode_matches_aer(mode, channel):
    from scipy import stats as sps
    cc = build_code("bitflip_rep_d3", "1", 3)
    nc = scheduler.build_noisy_circuit(cc, 0.02, channel, mode)
    aer = simulator.simulate(nc, 20_000, seed=555)
    cl = classical.run(classical.compile_program(cc, 0.02, channel, mode), 200_000, np.random.default_rng(8))
    w = 1 << np.arange(cc.n_clbits)
    a = np.bincount((aer.astype(np.int64) * w).sum(1), minlength=1 << cc.n_clbits)
    c = np.bincount((cl.astype(np.int64) * w).sum(1), minlength=1 << cc.n_clbits)
    na, ncl = a.sum(), c.sum()
    tot = a + c
    keep = np.minimum(tot * na / (na + ncl), tot * ncl / (na + ncl)) >= 5
    table = np.array([np.append(a[keep], a[~keep].sum()), np.append(c[keep], c[~keep].sum())])
    table = table[:, table.sum(0) > 0]
    assert sps.chi2_contingency(table, correction=False)[1] > 1e-4
