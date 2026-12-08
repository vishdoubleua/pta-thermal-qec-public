"""E6 noise terms: classical model and exact enumeration against Aer and against classical Monte Carlo."""
import math

import numpy as np
import pytest
from scipy import stats as sps

from src import bitflip_exact as bx
from src import classical, e6, noise, simulator
from src.codes import build_code

MECH = [("readout", 0.05), ("excitation", 0.2), ("depol2", 0.05)]


def _kw(mech, v):
    return {mech: v}


def _pattern_counts(bits):
    w = (bits.astype(np.int64) << np.arange(bits.shape[1], dtype=np.int64)).sum(axis=1)
    return np.bincount(w, minlength=2 ** bits.shape[1])


def _homogeneity_p(a, c):
    na, nc = a.sum(), c.sum()
    tot = a + c
    keep = np.minimum(tot * na / (na + nc), tot * nc / (na + nc)) >= 5
    table = np.array([np.append(a[keep], a[~keep].sum()), np.append(c[keep], c[~keep].sum())])
    table = table[:, table.sum(0) > 0]
    return sps.chi2_contingency(table, correction=False)[1] if table.shape[1] > 1 else 1.0


def test_defaults_leave_the_program_unchanged():
    cc = build_code("bitflip_rep_d5", "1", 3)
    a = classical.compile_program(cc, 4e-3, "exact")
    b = classical.compile_program(cc, 4e-3, "exact", readout=0.0, excitation=0.0, depol2=0.0)
    assert a.steps == b.steps


def test_step_counts():
    cc = build_code("bitflip_rep_d3", "1", 3)
    base = classical.compile_program(cc, 4e-3, "pta")
    r = classical.compile_program(cc, 4e-3, "pta", readout=1e-3)
    q = classical.compile_program(cc, 4e-3, "pta", depol2=1e-3)
    n_meas = sum(s.op == "meas" for s in base.steps)
    n_cx = sum(s.op == "cx" for s in base.steps)
    assert sum(s.op == "rflip" for s in r.steps) == n_meas == cc.n_clbits
    assert sum(s.op == "flip2" for s in q.steps) == n_cx
    assert all(s.p_pair == pytest.approx(4e-3 / 15) for s in q.steps if s.op == "flip2")


def test_gad_twirl_is_independent_of_the_excited_fraction():
    for n in (0.0, 1e-3, 1e-2, 0.3):
        tw = noise.pauli_twirl_probs(classical.gad_kraus(0.03, n))
        assert tw["X"] + tw["Y"] == pytest.approx(0.015, abs=1e-15)
    pr, pf, ps = classical.thermal_probs("exact", 0.01, 1.0, 0.1)
    pg = -math.expm1(-0.01)
    assert (pr, pf, ps) == pytest.approx((0.9 * pg, 0.0, 0.1 * pg))
    assert classical.thermal_probs("pta", 0.01, 1.0, 0.1) == pytest.approx((0.0, pg / 2, 0.0))
    assert classical.thermal_probs("exact", 0.01, 1.0, 0.0) == pytest.approx((pg, 0.0, 0.0))


def test_gad_kraus_is_trace_preserving_with_the_right_populations():
    kr = classical.gad_kraus(0.2, 0.1)
    assert noise.kraus_trace_defect(kr) < 1e-15
    rho1 = np.diag([0, 1]).astype(complex)
    rho0 = np.diag([1, 0]).astype(complex)
    assert noise.apply_kraus(kr, rho1)[0, 0].real == pytest.approx(0.9 * 0.2)
    assert noise.apply_kraus(kr, rho0)[1, 1].real == pytest.approx(0.1 * 0.2)


@pytest.mark.parametrize("mech,v", MECH)
@pytest.mark.parametrize("channel", ["exact", "pta"])
@pytest.mark.parametrize("state", ["0", "1"])
def test_classical_full_record_matches_aer(mech, v, channel, state):
    lam = 0.02
    cc = build_code("bitflip_rep_d3", state, 3)
    prog = classical.compile_program(cc, lam, channel, **_kw(mech, v))
    qc = e6.aer_circuit(prog, channel, excitation=v if mech == "excitation" else 0.0, depol2=v if mech == "depol2" else 0.0)
    backend = simulator.make_backend()
    res = backend.run(qc, shots=20_000, memory=True, seed_simulator=4242).result()
    from src.codes import memory_to_bits
    aer = memory_to_bits(res.get_memory(), cc.n_clbits)
    cl = classical.run(prog, 200_000, np.random.default_rng(77))
    assert _homogeneity_p(_pattern_counts(aer), _pattern_counts(cl)) > 1e-4


@pytest.mark.parametrize("mech,v", MECH)
@pytest.mark.parametrize("channel", ["exact", "pta"])
@pytest.mark.parametrize("state", ["0", "1"])
def test_enumeration_matches_classical_monte_carlo(mech, v, channel, state):
    cc = build_code("bitflip_rep_d3", state, 3)
    prog = classical.compile_program(cc, 0.01, channel, **_kw(mech, v))
    L = bx.all_likelihoods(bx.build_model(prog))
    assert L.sum() == pytest.approx(1.0, abs=1e-12)
    bits = classical.run(prog, 300_000, np.random.default_rng(31))
    counts = np.bincount(bx.records_from_bits(cc, bits), minlength=len(L))
    exp = L * counts.sum()
    keep = exp >= 5
    chi2 = (((counts[keep] - exp[keep]) ** 2) / exp[keep]).sum()
    oe, oo = exp[~keep].sum(), counts[~keep].sum()
    if oe > 0:
        chi2 += (oo - oe) ** 2 / oe
    dof = keep.sum() - (0 if oe > 0 else 1)
    assert sps.chi2.sf(chi2, dof) > 1e-4


@pytest.mark.parametrize("mech,v", MECH)
def test_direct_forward_pass_agrees_with_round_matrices(mech, v):
    cc = build_code("bitflip_rep_d3", "1", 3)
    prog = classical.compile_program(cc, 0.02, "exact", **_kw(mech, v))
    L = bx.all_likelihoods(bx.build_model(prog))
    bits = classical.run(prog, 200, np.random.default_rng(1))
    rec = bx.records_from_bits(cc, bits)
    for i in range(0, 200, 9):
        assert bx.likelihood_direct(prog, bits[i]) == pytest.approx(L[rec[i]], rel=1e-10)
