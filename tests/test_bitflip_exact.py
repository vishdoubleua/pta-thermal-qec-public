"""src/bitflip_exact.py: exact record likelihoods, MAP decoders and closed forms for the bit-flip code."""
import itertools

import numpy as np
import pytest
from scipy import stats as sps

from src import bitflip_exact as bx
from src import classical
from src.codes import build_code
from src.decoders import features


def lik_dict(code, lam, rounds=3, t2=1.0):
    return {(ch, h): bx.all_likelihoods(bx.model_for(code, str(h), lam, ch, t2_over_t1=t2, rounds=rounds))
            for ch in ("exact", "pta") for h in (0, 1)}


@pytest.mark.parametrize("d", [3, 5, 7])
@pytest.mark.parametrize("state", ["0", "1"])
def test_segment_assumptions_hold(d, state):
    prog = classical.compile_program(build_code(f"bitflip_rep_d{d}", state, 3), 4e-3, "pta")
    segs = bx.segments(prog)
    assert len(segs) == 4 and sum(len(s) for s in segs) == len(prog.steps)


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("channel", ["exact", "pta"])
@pytest.mark.parametrize("h", ["0", "1"])
def test_likelihoods_are_a_distribution(d, channel, h):
    L = bx.all_likelihoods(bx.model_for(f"bitflip_rep_d{d}", h, 8e-3, channel))
    assert L.shape == (bx.n_records(d),) and (L >= 0).all() and L.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("channel", ["exact", "pta"])
@pytest.mark.parametrize("h", ["0", "1"])
def test_round_matrices_equal_the_direct_forward_pass_for_every_d3_record(channel, h):
    cc = build_code("bitflip_rep_d3", h, 3)
    prog = classical.compile_program(cc, 0.02, channel)
    L = bx.all_likelihoods(bx.build_model(prog))
    S, X = 4, 8
    for rec in range(bx.n_records(3)):
        x, rest = rec % X, rec // X
        s = [(rest // S ** (2 - r)) % S for r in range(3)]
        bits = np.zeros(cc.n_clbits, dtype=np.uint8)
        for r in range(3):
            for j in range(2):
                bits[cc.syndrome_bits[r][j]] = (s[r] >> j) & 1
        for i in range(3):
            bits[cc.data_bits[i]] = (x >> i) & 1
        assert bx.likelihood_direct(prog, bits) == pytest.approx(L[rec], rel=1e-10, abs=1e-300)


def test_round_matrices_equal_the_direct_forward_pass_on_d5_samples():
    cc = build_code("bitflip_rep_d5", "1", 3)
    prog = classical.compile_program(cc, 8e-3, "exact")
    L = bx.all_likelihoods(bx.build_model(prog))
    bits = classical.run(prog, 300, np.random.default_rng(5))
    rec = bx.records_from_bits(cc, bits)
    for i in range(0, 300, 7):
        assert bx.likelihood_direct(prog, bits[i]) == pytest.approx(L[rec[i]], rel=1e-10)


@pytest.mark.parametrize("channel", ["exact", "pta"])
@pytest.mark.parametrize("h", ["0", "1"])
def test_brute_force_over_noise_realisations_one_round(channel, h):
    """Every noise location fires or not (2^k realisations): the exact record distribution of a one-round d=3
    circuit equals the round-matrix enumeration."""
    cc = build_code("bitflip_rep_d3", h, 1)
    prog = classical.compile_program(cc, 0.03, channel)
    bf = bx.brute_force_likelihoods(prog)
    L = bx.all_likelihoods(bx.build_model(prog))
    assert sum(bf.values()) == pytest.approx(1.0, abs=1e-12)
    for rec in range(bx.n_records(3, rounds=1)):
        x, s = rec % 8, rec // 8
        bits = [0] * cc.n_clbits
        for j in range(2):
            bits[cc.syndrome_bits[0][j]] = (s >> j) & 1
        for i in range(3):
            bits[cc.data_bits[i]] = (x >> i) & 1
        assert bf.get(tuple(bits), 0.0) == pytest.approx(L[rec], rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("h", ["0", "1"])
def test_enumeration_matches_classical_monte_carlo(h):
    cc = build_code("bitflip_rep_d3", h, 3)
    prog = classical.compile_program(cc, 0.01, "pta")
    L = bx.all_likelihoods(bx.build_model(prog))
    bits = classical.run(prog, 400_000, np.random.default_rng(17))
    counts = np.bincount(bx.records_from_bits(cc, bits), minlength=len(L))
    exp = L * counts.sum()
    keep = exp >= 5
    chi2 = (((counts[keep] - exp[keep]) ** 2) / exp[keep]).sum()
    other_o, other_e = counts[~keep].sum(), exp[~keep].sum()
    if other_e > 0:
        chi2 += (other_o - other_e) ** 2 / other_e
    dof = keep.sum() - (0 if other_e > 0 else 1)
    assert sps.chi2.sf(chi2, dof) > 1e-4


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("channel", ["exact", "pta"])
@pytest.mark.parametrize("state", ["0", "1"])
@pytest.mark.parametrize("lam", [1e-3, 8e-3])
def test_enumerated_majority_and_any1_equal_the_closed_form(d, channel, state, lam):
    code = f"bitflip_rep_d{d}"
    L = bx.all_likelihoods(bx.model_for(code, state, lam, channel)).reshape(-1, 1 << d)
    X = np.arange(1 << d)
    ones = sum((X >> i) & 1 for i in range(d))
    for name, est in (("any1", (ones > 0).astype(int)), ("majority", (ones > d // 2).astype(int))):
        ler = float((L * (est != int(state))[None, :]).sum())
        assert ler == pytest.approx(bx.closed_form_ler(code, state, lam, channel, name), rel=1e-9, abs=1e-18), name


def test_closed_form_matches_monte_carlo_where_failures_are_seen():
    cc = build_code("bitflip_rep_d3", "1", 3)
    prog = classical.compile_program(cc, 8e-3, "exact")
    n = 2_000_000
    data = classical.run(prog, n, np.random.default_rng(23))[:, cc.data_bits]
    k = int((data.sum(1) == 0).sum())
    p = bx.closed_form_ler("bitflip_rep_d3", "1", 8e-3, "exact", "any1")
    assert k > 30 and abs(k - n * p) < 5 * np.sqrt(n * p)


def test_data_durations_and_the_just_in_time_preparation():
    t0 = bx.data_noise_durations("bitflip_rep_d5", "0", 1e-3)
    t1 = bx.data_noise_durations("bitflip_rep_d5", "1", 1e-3)
    assert np.allclose(t0, t0[0]) and np.allclose(t1, t1[0])
    assert t1[0] - t0[0] == pytest.approx(0.5e-3)          # the |1_L> preparation X layer (0.5 lambda)
    # after preparation: the last data qubit's X sits one layer later (its first CNOT is in the second CNOT step),
    # so it spends the 0.5 lambda preparation layer in 0
    a = bx.data_noise_durations("bitflip_rep_d5", "1", 1e-3, after_preparation=True)
    assert np.allclose(a[:-1], t1[:-1]) and a[-1] == pytest.approx(t1[-1] - 0.5e-3)
    assert np.array_equal(bx.data_noise_durations("bitflip_rep_d5", "0", 1e-3, after_preparation=True), t0)


def _decide_all(lik, d):
    chunk = {k: v.reshape(-1, 1 << d) for k, v in lik.items()}
    return {k: v.ravel() for k, v in bx.decisions_chunk(chunk, d).items()}


@pytest.mark.parametrize("lam", [2e-3, 8e-3])
def test_map_minimises_the_state_averaged_error_under_its_own_prior(lam):
    lik = lik_dict("bitflip_rep_d3", lam)
    dec = _decide_all(lik, 3)
    for prior in ("exact", "pta"):
        avg = {name: sum((lik[(prior, L)] * bx.failure_weight(dec[name], L)).sum() for L in (0, 1)) / 2
               for name in ("full_exact", "full_pta", "parity_exact", "parity_pta", "majority", "any1")}
        best = avg[f"full_{prior}"]
        assert all(best <= v + 1e-15 for v in avg.values()), (prior, avg)
        # the parity-feature MAP is optimal among decoders that see only the parity features
        assert avg[f"parity_{prior}"] <= avg[f"parity_{'pta' if prior == 'exact' else 'exact'}"] + 1e-15


def test_parity_decoder_is_a_function_of_the_parity_features():
    lik = lik_dict("bitflip_rep_d3", 8e-3)
    dec = _decide_all(lik, 3)
    X = 8
    for prior in ("exact", "pta"):
        est = dec[f"parity_{prior}"].reshape(-1, X)
        par = np.array([bin(x).count("1") % 2 for x in range(X)])
        flip = np.where(est == 2, 2, est ^ par[None, :])
        comp = np.arange(X) ^ (X - 1)
        assert (flip == flip[:, comp]).all()


def test_oracle_knows_the_prepared_state():
    """With the prepared state known, the parity-feature oracle is at least as good as the uniform-prior decoder."""
    lik = lik_dict("bitflip_rep_d5", 8e-3)
    dec = _decide_all(lik, 5)
    for prior in ("exact", "pta"):
        for L in (0, 1):
            o = (lik[(prior, L)] * bx.failure_weight(dec[f"oracle_parity_{prior}_{L}"], L)).sum()
            u = (lik[(prior, L)] * bx.failure_weight(dec[f"parity_{prior}"], L)).sum()
            assert o <= u + 1e-15


def test_pymatching_keys_equal_the_event_features():
    cc = build_code("bitflip_rep_d5", "1", 3)
    prog = classical.compile_program(cc, 8e-3, "pta")
    bits = classical.run(prog, 5000, np.random.default_rng(3))
    syn, data = cc.split(bits)
    w = 1 << np.arange(4)
    s_list = [(syn[:, r, :].astype(np.int64) * w).sum(1) for r in range(3)]
    x = (data.astype(np.int64) * (1 << np.arange(5))).sum(1)
    assert np.array_equal(bx.pymatching_keys(s_list, x, 5), features(cc, bits).key)


@pytest.mark.parametrize("channel", ["exact", "pta"])
def test_likelihoods_do_not_depend_on_t2_over_t1(channel):
    ref = bx.all_likelihoods(bx.model_for("bitflip_rep_d3", "1", 4e-3, channel, t2_over_t1=1.0))
    for r in (0.5, 1.5, 2.0):
        assert np.array_equal(bx.all_likelihoods(bx.model_for("bitflip_rep_d3", "1", 4e-3, channel, t2_over_t1=r)), ref)


def test_exact_channel_zero_state_records_and_map():
    """|0_L> under the exact channel: only the all-zero record has probability > 0, and every full-record decoder
    returns 0 for it."""
    lik = lik_dict("bitflip_rep_d3", 8e-3)
    assert lik[("exact", 0)][0] == pytest.approx(1.0) and lik[("exact", 0)][1:].max() == 0.0
    dec = _decide_all(lik, 3)
    for name in ("full_exact", "full_pta", "parity_exact", "parity_pta", "majority", "any1"):
        assert dec[name][0] == 0, name


def test_ties_count_one_half():
    assert list(bx.failure_weight(np.array([0, 1, 2]), 1)) == [1.0, 0.0, 0.5]
    a = np.array([1.0, 2.0, 3.0])
    assert list(bx._decide(a, np.array([1.0 + 1e-15, 1.0, 4.0]))) == [2, 0, 1]


def test_record_index_round_trip():
    d = 3
    for s0, s1, s2, x in itertools.islice(itertools.product(range(4), range(4), range(4), range(8)), 0, 512, 37):
        assert bx.record_index([s0, s1, s2], x, d) == ((s0 * 4 + s1) * 4 + s2) * 8 + x


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("lam", [2.5e-4, 8e-3])
def test_exact_map_is_any_recorded_bit(d, lam):
    """Under the exact channel |0_L> gives the all-zero record with certainty, so the exact-prior full-record MAP
    outputs 1 for every other record: its |1_L> error rate is exactly P(all-zero record | 1_L)."""
    lik = lik_dict(f"bitflip_rep_d{d}", lam)
    dec = _decide_all(lik, d)["full_exact"]
    assert dec[0] == 0 and (dec[1:][lik[("exact", 1)][1:] > 0] == 1).all()
    ler = (lik[("exact", 1)] * bx.failure_weight(dec, 1)).sum()
    assert ler == pytest.approx(lik[("exact", 1)][0], rel=1e-12)
