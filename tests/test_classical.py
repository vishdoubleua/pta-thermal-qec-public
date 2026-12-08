"""src/classical.py: the classical bit-flip simulator agrees with the scheduler/Aer pipeline."""
import math

import numpy as np
import pytest
from scipy import stats as sps

from src import classical, scheduler, simulator
from src.codes import build_code

CODES = [("bitflip_rep_d3", 3), ("bitflip_rep_d5", 5), ("bitflip_rep_d7", 7)]


def test_channel_probabilities():
    tau = 0.013
    pg = -math.expm1(-tau)
    for r in (0.5, 1.0, 1.5, 2.0):
        assert classical.channel_probs("exact", tau, r) == pytest.approx((pg, 0.0), abs=1e-15)
        assert classical.channel_probs("pta", tau, r) == pytest.approx((0.0, pg / 2), abs=1e-15)
    # the reset approximation equals the exact channel at T2 = T1 and resets more often at T2 > T1
    assert classical.channel_probs("reset", tau, 1.0) == pytest.approx((pg, 0.0), abs=1e-15)
    assert classical.channel_probs("reset", tau, 2.0)[0] < pg
    with pytest.raises(ValueError):
        classical.channel_probs("bogus", tau)


@pytest.mark.parametrize("code,d", CODES)
@pytest.mark.parametrize("state", ["0", "1"])
def test_program_follows_the_aer_emission_order(code, d, state):
    """Same layers, same placements, same order as scheduler.build_noisy_circuit (labels identify every channel)."""
    cc = build_code(code, state, 3)
    nc = scheduler.build_noisy_circuit(cc, 4e-3, "pta")
    prog = classical.compile_program(cc, 4e-3, "pta")
    aer = []
    for inst in nc.circuit.data:
        name = inst.operation.name
        qs = tuple(nc.circuit.find_bit(q).index for q in inst.qubits)
        if (inst.operation.label or "").startswith("noise|"):
            aer.append(("noise", qs, inst.operation.label))
        elif name == "reset":
            aer[-1] = (aer[-1][0], aer[-1][1], "reset")
        elif name == "measure":
            aer.append(("meas", qs, None))
        else:
            aer.append((name, qs, None))
    mine = []
    for s in prog.steps:
        if s.op == "noise":
            mine.append(("noise", s.qubits, prog.placements[s.placement].label))
        elif s.op == "meas":
            mine.append(("meas", s.qubits, "reset" if s.reset_after else None))
        else:
            mine.append((s.op, s.qubits, None))
    assert mine == aer
    assert sum(s.op == "noise" for s in prog.steps) == len(nc.placements)


@pytest.mark.parametrize("code,d", CODES)
@pytest.mark.parametrize("state", ["0", "1"])
def test_noiseless_output_equals_aer(code, d, state):
    cc = build_code(code, state, 3)
    nc = scheduler.build_noisy_circuit(cc, 4e-3, None)
    aer = simulator.simulate(nc, 20, seed=1)
    cl = classical.run(classical.compile_program(cc, 4e-3, None), 20, np.random.default_rng(0))
    assert (aer == cl).all() and (cl == cl[0]).all()


def test_injected_x_errors_propagate_like_aer():
    """Deterministic X errors (the code builders' test hooks) give the same bits classically and in Aer."""
    cc = build_code("bitflip_rep_d5", "1", 3, inject=[(1, 2, "X"), (3, 0, "X")], inject_mid=[(0, 1, 1, 6, "X")])
    nc = scheduler.build_noisy_circuit(cc, 4e-3, None)
    aer = simulator.simulate(nc, 5, seed=3)
    cl = classical.run(classical.compile_program(cc, 4e-3, None), 5, np.random.default_rng(0))
    assert (aer == cl).all()


@pytest.mark.parametrize("channel", ["exact", "pta"])
def test_output_is_independent_of_t2_over_t1(channel):
    """P4 premise: bit-identical samples for every T2/T1 at the same seed."""
    cc = build_code("bitflip_rep_d5", "1", 3)
    ref = None
    for r in (0.5, 1.0, 1.5, 2.0):
        out = classical.run(classical.compile_program(cc, 8e-3, channel, t2_over_t1=r), 20_000, np.random.default_rng(7))
        if ref is None:
            ref = out
        assert np.array_equal(out, ref), r


def test_subset_sampling_has_the_bernoulli_rate():
    cc = build_code("bitflip_rep_d3", "1", 1)
    prog = classical.compile_program(cc, 1e-2, "exact", noise_mode="meas_only")
    n = 400_000
    bits = classical.run(prog, n, np.random.default_rng(11))
    # data qubits: reset with probability p_gamma(10 lam) twice (round measurement window, final readout window)
    p = -math.expm1(-0.1)
    keep = (1 - p) ** 2
    rate = bits[:, cc.data_bits].mean()
    assert abs(rate - keep) < 5 * math.sqrt(keep * (1 - keep) / (n * 3))


def _pattern_counts(bits):
    w = (bits.astype(np.int64) << np.arange(bits.shape[1], dtype=np.int64)).sum(axis=1)
    return np.bincount(w, minlength=2 ** bits.shape[1])


@pytest.mark.parametrize("channel", ["exact", "pta", "reset"])
@pytest.mark.parametrize("state", ["0", "1"])
@pytest.mark.parametrize("r", [0.5, 1.0, 2.0])
def test_full_record_distribution_matches_aer_at_high_noise(channel, state, r):
    """Every classical bit (syndromes and data) of bit-flip d=3 has the Aer joint distribution (chi-square)."""
    if channel == "reset" and r < 1.0:
        pytest.skip("the reset approximation is used for T2 > T1 only")
    lam = 0.02
    cc = build_code("bitflip_rep_d3", state, 3)
    nc = scheduler.build_noisy_circuit(cc, lam, channel, t2_over_t1=r)
    aer = simulator.simulate(nc, 20_000, seed=12345 + int(10 * r))
    cl = classical.run(classical.compile_program(cc, lam, channel, t2_over_t1=r), 200_000, np.random.default_rng(99))
    a, c = _pattern_counts(aer), _pattern_counts(cl)
    keep = (a + c * aer.shape[0] / cl.shape[0]) >= 5
    table = np.array([np.append(a[keep], a[~keep].sum()), np.append(c[keep], c[~keep].sum())])
    table = table[:, table.sum(axis=0) > 0]
    p = sps.chi2_contingency(table)[1] if table.shape[1] > 1 else 1.0
    assert p > 1e-4, p


def test_sample_uses_its_own_seed_namespace_and_rejects_quantum_circuits():
    rc = simulator.RunConfig("bitflip_rep_d3", "1", 4e-3, "exact")
    assert classical.batch_seed(rc, 0) != simulator.batch_seed(rc.hash, 0)
    (b0, s0, x0), = list(classical.sample(rc, 1000, batch_size=1000))
    (_, s1, x1), = list(classical.sample(rc, 1000, batch_size=1000))
    assert b0 == 0 and s0 == s1 and np.array_equal(x0, x1)        # deterministic from (hash, batch index)
    with pytest.raises(ValueError):
        next(classical.sample(simulator.RunConfig("phaseflip_rep_d3", "+", 4e-3, "exact"), 10))
    with pytest.raises(ValueError):
        classical.compile_program(build_code("phaseflip_rep_d3", "+", 3), 4e-3, "exact")
