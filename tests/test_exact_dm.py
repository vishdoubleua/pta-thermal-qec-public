"""Ground-truth check of the Aer channel representations against an exact density-matrix reference.

tests/exact_dm.py enumerates the outcome distribution of bitflip_rep_d3 (5 qubits) without Aer.
Fast tests validate that reference and compare 2e4-shot Aer runs of both representations
(Kraus / mixture); the slow variant uses 3e5 shots per sample (`pytest -m slow`).
"""
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from scipy import stats

from src import scheduler as S, simulator as M
from src.codes import build_code
from tests.exact_dm import exact_distribution


def gof_p(counts, probs, min_exp=5.0):
    exp = probs * counts.sum()
    keep = exp >= min_exp
    o, e = list(counts[keep]), list(exp[keep])
    if (~keep).any() and exp[~keep].sum() > 1e-9:
        o.append(counts[~keep].sum())
        e.append(exp[~keep].sum())
    o, e = np.array(o, float), np.array(e, float)
    e *= o.sum() / e.sum()
    return stats.chi2.sf(((o - e) ** 2 / e).sum(), len(o) - 1)


def sample_counts(nc, shots, seed):
    bits = M.simulate(nc, shots, seed)
    idx = (bits.astype(np.int64) << np.arange(bits.shape[1])).sum(1)
    return np.bincount(idx, minlength=2 ** bits.shape[1])


# ------------------------------------------------------------ the reference itself
def test_reference_noiseless_is_deterministic():
    cc = build_code("bitflip_rep_d3", "1")
    d = exact_distribution(S.build_noisy_circuit(cc, 1e-3, None).circuit, None)
    assert d.sum() == pytest.approx(1.0) and d.max() == pytest.approx(1.0)
    bits = np.array([(int(d.argmax()) >> i) & 1 for i in range(cc.n_clbits)], dtype=np.uint8)
    syn, data = cc.split(bits[None, :])
    assert not syn.any() and (data == 1).all()


def test_reference_matches_analytic_single_qubit_decay_and_dephasing():
    tau, T2 = 0.4, 0.7
    for ratio, pred in ((1.0, math.exp(-tau)), (0.7, math.exp(-tau))):
        qc = QuantumCircuit(1, 1)
        qc.x(0)
        qc.append(S.channel_instruction("exact", tau, ratio), [0])
        qc.data[-1].operation.label = f"noise|0|0|post|{tau:.9e}"
        qc.measure(0, 0)
        d = exact_distribution(qc, "exact", ratio)
        assert d[1] == pytest.approx(pred, abs=1e-12) and d.sum() == pytest.approx(1)
    qc = QuantumCircuit(1, 1)                     # |+> after dephasing+decay, measured in X: P(0) = (1 + e^{-tau/T2})/2
    qc.h(0)
    qc.append(S.channel_instruction("exact", tau, T2), [0])
    qc.data[-1].operation.label = f"noise|0|0|post|{tau:.9e}"
    qc.h(0)
    qc.measure(0, 0)
    assert exact_distribution(qc, "exact", T2)[0] == pytest.approx((1 + math.exp(-tau / T2)) / 2, abs=1e-12)


@pytest.mark.parametrize("channel,ratio", [("exact", 1.0), ("exact", 0.5), ("exact", 1.5), ("pta", 1.0)])
def test_reference_is_representation_independent(channel, ratio):
    cc = build_code("bitflip_rep_d3", "1")
    a = exact_distribution(S.build_noisy_circuit(cc, 0.05, channel, t2_over_t1=ratio, form="auto").circuit, channel, ratio)
    b = exact_distribution(S.build_noisy_circuit(cc, 0.05, channel, t2_over_t1=ratio, form="kraus").circuit, channel, ratio)
    assert a.sum() == pytest.approx(1.0, abs=1e-9) and np.abs(a - b).max() < 1e-12


# ------------------------------------------------------- Aer vs the reference
CASES = [("bitflip_rep_d3", "1", "exact", 1.0), ("bitflip_rep_d3", "1", "exact", 0.5),
         ("bitflip_rep_d3", "1", "exact", 1.5), ("bitflip_rep_d3", "1", "pta", 1.0),
         ("phaseflip_rep_d3", "+", "exact", 1.0)]


def _check(code, state, channel, ratio, shots):
    cc = build_code(code, state)
    for form in ("auto", "kraus"):
        nc = S.build_noisy_circuit(cc, 0.05, channel, "all_ops", ratio, form=form)
        truth = exact_distribution(nc.circuit, channel, ratio)
        p = gof_p(sample_counts(nc, shots, M.batch_seed(f"dm-{code}-{channel}-{ratio}-{form}", 0)), truth)
        assert p > 1e-3, f"{code} {channel} T2/T1={ratio} form={form}: GOF p = {p:.2e}"


@pytest.mark.parametrize("code,state,channel,ratio", CASES)
def test_aer_forms_match_exact_distribution(code, state, channel, ratio):
    _check(code, state, channel, ratio, 20_000)


@pytest.mark.slow
@pytest.mark.parametrize("code,state,channel,ratio", CASES)
def test_aer_forms_match_exact_distribution_high_statistics(code, state, channel, ratio):
    _check(code, state, channel, ratio, 300_000)


# ===================== non-selective in-place reference (scales to 13 qubits) =====================
from tests.exact_dm import cached_readout_distribution, exact_readout_distribution  # noqa: E402


def _marginal_of_enumeration(cc, full, readout):
    """Marginalise the full-register enumeration onto the readout clbits (index = sum bit_i << i)."""
    out = np.zeros(1 << len(readout))
    for b, p in enumerate(full):
        out[sum(((b >> cc.data_bits[q]) & 1) << i for i, q in enumerate(readout))] += p
    return out


VALID = [("bitflip_rep_d3", "1", "exact", 1.0), ("bitflip_rep_d3", "1", "exact", 0.5),
         ("bitflip_rep_d3", "1", "exact", 1.5), ("bitflip_rep_d3", "0", "pta", 1.0),
         ("bitflip_rep_d3", "1", "reset", 1.5), ("phaseflip_rep_d3", "+", "exact", 1.0),
         ("phaseflip_rep_d3", "-", "pta", 1.0)]


@pytest.mark.parametrize("code,state,channel,ratio", VALID)
def test_nonselective_reference_matches_branching_enumeration(code, state, channel, ratio):
    cc = build_code(code, state)
    nc = S.build_noisy_circuit(cc, 0.05, channel, "all_ops", ratio)
    full = exact_distribution(nc.circuit, channel, ratio)
    for readout in ([0, 1, 2], [2, 0, 1], [1]):                    # includes permuted / partial readouts
        got = exact_readout_distribution(nc.circuit, channel, ratio, readout)
        assert got.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.abs(got - _marginal_of_enumeration(cc, full, readout)).max() < 1e-12


def test_nonselective_reference_complex_path_with_injected_Y_and_Z():
    """A Y gate forces the complex128 code path; compare with the enumeration."""
    for inject in ([(1, 1, "Y")], [(0, 2, "Z"), (1, 0, "X")]):
        cc = build_code("bitflip_rep_d3", "1", inject=inject)
        nc = S.build_noisy_circuit(cc, 0.05, "exact")
        full = exact_distribution(nc.circuit, "exact", 1.0)
        got = exact_readout_distribution(nc.circuit, "exact", 1.0, [0, 1, 2])
        assert np.abs(got - _marginal_of_enumeration(cc, full, [0, 1, 2])).max() < 1e-12


def test_nonselective_reference_bare_midcircuit_measure_dephases():
    qc = QuantumCircuit(1, 2)
    qc.h(0)
    qc.measure(0, 0)           # mid-circuit, no reset: non-selective -> dephase
    qc.h(0)
    qc.measure(0, 1)
    d = exact_readout_distribution(qc, None, 1.0, [0])
    assert d == pytest.approx([0.5, 0.5], abs=1e-12)              # without the dephasing it would be [1, 0]


def test_nonselective_reference_single_qubit_analytic():
    tau = 0.4
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.append(S.channel_instruction("exact", tau, 1.0), [0])
    qc.data[-1].operation.label = f"noise|0|0|post|{tau:.9e}"
    qc.measure(0, 0)
    d = exact_readout_distribution(qc, "exact", 1.0, [0])
    assert d[1] == pytest.approx(math.exp(-tau), abs=1e-12) and d[0] == pytest.approx(1 - math.exp(-tau), abs=1e-12)


def test_reference_cache_roundtrip_and_key(tmp_path, monkeypatch):
    import tests.exact_dm as E
    monkeypatch.setattr(E, "CACHE_DIR", tmp_path)
    cc = build_code("bitflip_rep_d3", "1")
    nc = S.build_noisy_circuit(cc, 0.05, "exact")
    a = cached_readout_distribution(nc.circuit, "exact", 1.0, [0, 1, 2])
    assert len(list(tmp_path.glob("*.npy"))) == 1
    b = cached_readout_distribution(nc.circuit, "exact", 1.0, [0, 1, 2])
    assert (a == b).all() and len(list(tmp_path.glob("*.npy"))) == 1
    cached_readout_distribution(nc.circuit, "exact", 0.5, [0, 1, 2])          # different T2/T1 -> new entry
    assert len(list(tmp_path.glob("*.npy"))) == 2
    part = cached_readout_distribution(nc.circuit, "exact", 1.0, [0, 1])      # same diagonal, other marginal
    assert len(list(tmp_path.glob("*.npy"))) == 2 and part.shape == (4,) and part.sum() == pytest.approx(1.0)
    assert part == pytest.approx(a[:4] + a[4:], abs=1e-12)                      # index = b0 + 2 b1 (+ 4 b2)
