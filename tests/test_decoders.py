"""Step 8 tests: detection events, lookup tables, matching decoder, Stim translation, seed discipline."""
import math

import numpy as np
import pytest

from src import scheduler as S, simulator as M
from src.codes import build_code
from src.decoders import (LookupTable, MatchingDecoder, TableDecoder, TextbookSteane, assert_no_overlap, failures,
                          features, logical_error_rate, make_decoders, pta_stim_circuit, sample_clbits, sample_features,
                          table_decoder)
from src.decoders.table import _subset

LAM = 4e-3


def inj_features(name, state, inject=(), inject_mid=(), shots=4, seed=5, stabs="relevant"):
    """Features of a noiseless run (scheduled circuit through Aer) with deterministic injected faults."""
    cc = build_code(name, state, inject=inject, inject_mid=inject_mid)
    bits = M.simulate(S.build_noisy_circuit(cc, LAM, None), shots, seed)
    return cc, features(cc, bits, stabs)


# ------------------------------------------------------------------ detection events
def test_events_layout_bitflip_d3_data_error_before_round_1():
    cc, f = inj_features("bitflip_rep_d3", "1", inject=[(1, 1, "X")])
    # round-major, 2 relevant stabilisers per round, then the final data syndrome:
    # r0 = clean, r1 = both neighbours of qubit 1 fire, r2 = unchanged (no event), final check = unchanged
    assert f.n_det == 3 * 2 + 2 == 8
    assert (f.events == [[0, 0, 1, 1, 0, 0, 0, 0]] * 4).all()
    assert (f.y == 1).all() and (f.final_syn == 0b11).all()          # parity of all data flipped by one X


def test_events_steane_single_error_timing_and_binary_syndrome():
    for q in range(7):
        for rd, want_round in ((0, 0), (1, 1), (2, 2)):
            cc, f = inj_features("steane", "0", inject=[(rd, q, "X")], shots=2)
            syn = [((q + 1) >> j) & 1 for j in range(3)]
            ev = f.events[0].reshape(-1)
            expected = np.zeros(12, dtype=np.uint8)
            expected[3 * want_round: 3 * want_round + 3] = syn
            assert (ev == expected).all(), (q, rd)
            assert f.y[0] == 1 and int(f.final_syn[0]) == sum(s << j for j, s in enumerate(syn))
        cc, f = inj_features("steane", "0", inject=[(3, q, "X")], shots=2)          # after the last round
        expected = np.zeros(12, dtype=np.uint8)
        expected[9:] = [((q + 1) >> j) & 1 for j in range(3)]
        assert (f.events[0] == expected).all()


def test_events_noiseless_all_zero_and_label_zero_for_every_state():
    for name, state in [("bitflip_rep_d5", "1"), ("phaseflip_rep_d3", "-"), ("steane", "1"), ("steane", "+")]:
        cc, f = inj_features(name, state)
        assert not f.events.any() and not f.y.any() and not f.final_syn.any()


def test_all_stabs_option_adds_the_other_type():
    cc, f_all = inj_features("steane", "0", inject=[(0, 2, "Z")], stabs="all")      # Z error: X-type stabs fire
    assert f_all.n_det == 3 * 6 + 3
    ev = f_all.events[0]
    assert ev[:3].sum() == 0 and ev[3:6].sum() > 0                                  # round 0: Z stabs quiet, X stabs fire
    cc, f_rel = inj_features("steane", "0", inject=[(0, 2, "Z")])
    assert not f_rel.events.any() and f_rel.y[0] == 0                                # relevant-only decoders never see it


# -------------------------------------------------------------------- lookup tables
def _feats(keys, ys, role="train"):
    keys, ys = np.asarray(keys, np.int64), np.asarray(ys, np.uint8)
    return features_stub(keys, ys, role)


def features_stub(keys, ys, role):
    from src.decoders.events import Features
    n = len(keys)
    return Features(np.zeros((n, 1), np.uint8), keys, np.zeros(n, np.int64), ys, role, [], 1, "relevant")


def test_table_majority_ties_and_unseen_go_to_fallback():
    t = LookupTable().fit(_feats([1, 1, 1, 2, 2, 3, 3, 3, 3], [1, 1, 0, 0, 0, 1, 0, 1, 0]))
    flip, decided = t.lookup(np.array([1, 2, 3, 4, 0]))
    assert flip.tolist()[:2] == [1, 0] and decided.tolist() == [True, True, False, False, False]   # 3: tie, 4/0: unseen
    assert t.n_histories == 3 and t.n_train == 9
    empty = LookupTable()
    assert not empty.lookup(np.array([5]))[1].any()


def test_table_refuses_test_data_and_decoder_refuses_train_data():
    with pytest.raises(ValueError):
        LookupTable().fit(_feats([1], [0], role="test"))
    cc, f = inj_features("steane", "0")
    f.role = "train"
    with pytest.raises(ValueError):
        logical_error_rate(f, TextbookSteane())


def test_table_decoder_reports_fallback_fraction_and_chain():
    class Const:                                   # fallback that always answers 1
        def predict(self, feats):
            return np.ones(feats.shots, np.uint8), {"fallback_fraction": 0.0}

    tab = LookupTable().fit(_feats([1, 1, 2], [0, 0, 1]))
    dec = TableDecoder(tab, Const(), "t")
    flip, info = dec.predict(_feats([1, 2, 7, 8], [0, 0, 0, 0], role="test"))
    assert flip.tolist() == [0, 1, 1, 1] and info["fallback_fraction"] == 0.5
    assert info["fallback_info"]["fallback_fraction"] == 0.0 and info["n_histories"] == 2
    flip, info = dec.predict(_feats([1, 2], [0, 0], role="test"))
    assert info["fallback_fraction"] == 0.0 and "fallback_info" not in info


# ---------------------------------------------------------------- Stim translation
def test_stim_translation_is_deterministic_noiseless_and_complete():
    for name, state in [("bitflip_rep_d3", "1"), ("phaseflip_rep_d3", "-"), ("bitflip_rep_d5", "0"), ("steane", "+")]:
        cc = build_code(name, state)
        circ, rec = pta_stim_circuit(cc, 1e-12)
        assert circ.num_measurements == cc.n_clbits and sorted(rec) == list(range(cc.n_clbits))
        _, nc = (cc, S.build_noisy_circuit(cc, 1e-12, None))
        aer = M.simulate(nc, 16, 3)
        stim_bits = sample_clbits(circ, rec, 16, cc.n_clbits, seed=1)
        syn_a, _ = cc.split(aer)
        syn_s, _ = cc.split(stim_bits)
        assert not syn_a.any() and not syn_s.any()
        if name != "steane":
            assert (aer == stim_bits).all()                         # deterministic circuits: bit-for-bit identical
        det = circ.compile_detector_sampler(seed=2).sample(32)
        assert det.shape[1] == (cc.rounds * len(cc.final_check_stabs) + len(cc.final_check_stabs)) and not det.any()


def _two_prop_z(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    if p in (0, 1):
        return 0.0
    return (k1 / n1 - k2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))


@pytest.mark.parametrize("name,state,lam,ratio,n_aer", [
    ("bitflip_rep_d3", "1", 8e-3, 1.0, 150_000), ("phaseflip_rep_d3", "+", 8e-3, 1.0, 150_000),
    ("bitflip_rep_d5", "0", 8e-3, 1.0, 60_000),
    # at T2 = T1 the PTA probabilities p_x, p_y, p_z are nearly equal, which hides X<->Z mix-ups in the
    # translation; T2/T1 = 0.5 makes p_z >> p_x and tests the Pauli assignment
    ("bitflip_rep_d3", "1", 8e-3, 0.5, 150_000), ("phaseflip_rep_d3", "+", 8e-3, 0.5, 150_000)])
def test_stim_pta_statistics_match_aer_pta(name, state, lam, ratio, n_aer):
    """The Stim translation of the PTA circuit and the Aer PTA circuit give the same statistics."""
    cc = build_code(name, state)
    circ, rec = pta_stim_circuit(cc, lam, t2_over_t1=ratio)
    n_stim = 600_000
    stim_bits = sample_clbits(circ, rec, n_stim, cc.n_clbits, seed=12345)
    nc = S.build_noisy_circuit(cc, lam, "pta", t2_over_t1=ratio)
    aer_bits = np.concatenate([M.simulate(nc, 10_000, M.batch_seed(f"stim-vs-aer-{name}-{ratio}", b))
                               for b in range(n_aer // 10_000)])
    z_all = []
    for c in range(cc.n_clbits):                                     # every syndrome and data bit
        z_all.append(_two_prop_z(int(stim_bits[:, c].sum()), n_stim, int(aer_bits[:, c].sum()), len(aer_bits)))
    fs, fa = features(cc, stim_bits), features(cc, aer_bits)
    for k in range(fs.n_det):                                        # every detector
        z_all.append(_two_prop_z(int(fs.events[:, k].sum()), n_stim, int(fa.events[:, k].sum()), len(aer_bits)))
    z_all.append(_two_prop_z(int(fs.y.sum()), n_stim, int(fa.y.sum()), len(aer_bits)))       # raw logical flip
    cnt_s, cnt_a = fs.events.sum(1), fa.events.sum(1)                # number of events per shot
    for m in range(1, 4):
        z_all.append(_two_prop_z(int((cnt_s == m).sum()), n_stim, int((cnt_a == m).sum()), len(aer_bits)))
    assert max(abs(z) for z in z_all) < 4.5, sorted(z_all, key=abs)[-3:]
    assert (np.array(z_all) ** 2).mean() < 2.0                       # no overall bias either (E[z^2] = 1)
    # stim's own DEM-based expectation of the event rate of the first detector agrees too
    dem_sampler = circ.compile_detector_sampler(seed=7)
    det = dem_sampler.sample(200_000)
    assert abs(det[:, 0].mean() - fa.events[:, 0].mean()) < 5 * math.sqrt(0.25 / len(aer_bits) + 0.25 / 200_000)


# ----------------------------------------------------------------- matching decoder
@pytest.mark.parametrize("name,state", [("bitflip_rep_d3", "1"), ("bitflip_rep_d5", "0"), ("phaseflip_rep_d3", "+"),
                                        ("phaseflip_rep_d5", "-")])
def test_matching_corrects_every_single_fault(name, state):
    cc0 = build_code(name, state)
    dec = MatchingDecoder(cc0, LAM)
    n_fail = n_cases = 0
    d = cc0.n_data
    readout_err = "X" if cc0.readout_basis == "Z" else "Z"            # the fault type that flips the readout
    for q in range(d):
        for rd in range(cc0.rounds + 1):                              # incl. after the last round
            for p in (readout_err, "Y"):
                cc, f = inj_features(name, state, inject=[(rd, q, p)], shots=2)
                n_cases += 1
                n_fail += int(failures(f, dec.predict(f)[0]).any())
    for r in range(cc0.rounds):                                       # measurement-flipping ancilla faults
        for j, stab in enumerate(cc0.stabilizers):
            ancilla_flip = "X" if stab.kind == "Z" else "Z"
            for k in (1, 2):
                cc, f = inj_features(name, state, inject_mid=[(r, j, k, cc0.ancilla(j), ancilla_flip)], shots=2)
                n_cases += 1
                n_fail += int(failures(f, dec.predict(f)[0]).any())
    assert n_cases > 20 and n_fail == 0, f"{n_fail}/{n_cases} single faults mis-corrected"


def test_matching_d5_corrects_double_faults_and_d3_does_not_always():
    cc0 = build_code("bitflip_rep_d5", "1")
    dec = MatchingDecoder(cc0, LAM)
    for (q1, r1), (q2, r2) in [((1, 0), (2, 0)), ((0, 1), (4, 1)), ((2, 1), (3, 2)), ((1, 0), (1, 2)), ((3, 3), (0, 0))]:
        cc, f = inj_features("bitflip_rep_d5", "1", inject=[(r1, q1, "X"), (r2, q2, "X")], shots=2)
        assert not failures(f, dec.predict(f)[0]).any(), ((q1, r1), (q2, r2))
    cc3 = build_code("bitflip_rep_d3", "1")
    dec3 = MatchingDecoder(cc3, LAM)
    cc, f = inj_features("bitflip_rep_d3", "1", inject=[(0, 0, "X"), (0, 1, "X")], shots=2)   # weight 2 > (3-1)/2
    assert failures(f, dec3.predict(f)[0]).all()


def test_matching_rejects_mismatched_features():
    cc = build_code("bitflip_rep_d3", "1")
    dec = MatchingDecoder(cc, LAM)
    _, f = inj_features("bitflip_rep_d5", "1")
    with pytest.raises(AssertionError):
        dec.predict(f)


# -------------------------------------------- learned vs Pauli-prior under PTA noise
def test_pta_trained_table_roughly_matches_matching_on_pta_shots_d3():
    rc_train = M.RunConfig("bitflip_rep_d3", "1", 8e-3, "pta", role="train")
    rc_test = M.RunConfig("bitflip_rep_d3", "1", 8e-3, "pta", role="test")
    train = sample_features(rc_train, 100_000, out_dir=None)
    test = sample_features(rc_test, 100_000, out_dir=None)
    assert_no_overlap([train], [test])
    cc, _ = M.prepare(rc_test)
    matching = MatchingDecoder(cc, 8e-3)
    table = table_decoder(train, matching, 'pta-trained')              # PTA-trained table + matching fallback
    k_m, n, _ = logical_error_rate(test, matching)
    k_t, _, info = logical_error_rate(test, table)
    assert k_m > 500                                                  # informative
    sigma = math.sqrt(k_m)
    assert k_t <= k_m + 3 * sigma and k_t >= 0.8 * k_m, (k_t, k_m)    # equal or slightly better; much worse = bug
    assert info["fallback_fraction"] < 0.05


# ------------------------------------------------------------ Steane single faults
@pytest.fixture(scope="module")
def steane_tables():
    """PTA-trained table from Stim samples (fast), exact-trained table from a small Aer run."""
    cc = build_code("steane", "0")
    circ, rec = pta_stim_circuit(cc, 8e-3)
    stim_bits = sample_clbits(circ, rec, 300_000, cc.n_clbits, seed=99)
    pta_train = features(cc, stim_bits, role="train")
    pauli = table_decoder(pta_train, TextbookSteane(), "pta-trained")
    exact_train = sample_features(M.RunConfig("steane", "0", 8e-3, "exact", role="train"), 20_000, out_dir=None)
    return pauli, table_decoder(exact_train, TextbookSteane(), "exact-trained")


@pytest.mark.parametrize("which", ["textbook", "pauli-prior", "noise-aware"])
def test_steane_decoders_correct_every_single_data_error(which, steane_tables):
    dec = {"textbook": TextbookSteane(), "pauli-prior": steane_tables[0], "noise-aware": steane_tables[1]}[which]
    for q in range(7):
        for rd in range(4):
            cc, f = inj_features("steane", "0", inject=[(rd, q, "X")], shots=2)
            assert not failures(f, dec.predict(f)[0]).any(), (which, q, rd)
    cc, f = inj_features("steane", "0")                               # no error at all
    assert not failures(f, dec.predict(f)[0]).any()


def test_steane_decoders_x_basis_state_single_z_errors():
    cc0 = build_code("steane", "+")
    for q in range(7):
        cc, f = inj_features("steane", "+", inject=[(1, q, "Z")], shots=2)
        assert f.y[0] == 1 and not failures(f, TextbookSteane().predict(f)[0]).any()


# ------------------------------------------------------------------ seed discipline
def test_train_and_test_seed_intervals_never_overlap_and_overlap_is_detected():
    rc_tr = M.RunConfig("steane", "0", 1e-3, "exact", role="train")
    rc_te = M.RunConfig("steane", "0", 1e-3, "exact", role="test")
    from src.decoders.events import Features

    def fake(rc, n_batches, shots=10_000):
        iv = [(M.batch_seed(rc.hash, b), M.batch_seed(rc.hash, b) + shots) for b in range(n_batches)]
        return Features(np.zeros((1, 1), np.uint8), np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.uint8),
                        rc.role, iv, 1, "relevant")

    assert_no_overlap([fake(rc_tr, 200)], [fake(rc_te, 200)])        # the real campaign sizes (>= 100 batches each)
    same_role_as_test = fake(rc_tr, 3)
    clash = fake(rc_te, 3)
    clash.role = "train"
    with pytest.raises(AssertionError):
        assert_no_overlap([same_role_as_test], [same_role_as_test])    # train/test roles mixed up
    t, u = fake(rc_tr, 2), fake(rc_te, 2)
    u.intervals[0] = (t.intervals[0][0] + 5_000, t.intervals[0][0] + 15_000)            # forced overlap
    with pytest.raises(AssertionError):
        assert_no_overlap([t], [u])


def test_real_train_and_test_features_have_disjoint_seeds():
    tr = sample_features(M.RunConfig("bitflip_rep_d3", "1", 8e-3, "exact", role="train"), 20_000, out_dir=None)
    te = sample_features(M.RunConfig("bitflip_rep_d3", "1", 8e-3, "exact", role="test"), 20_000, out_dir=None)
    assert_no_overlap([tr], [te])
    assert tr.role == "train" and te.role == "test" and len(tr.intervals) == 2
    assert not (tr.key[:1000] == te.key[:1000]).all()                  # different shots, not the same stream


def test_sample_features_saves_and_reuses_batches(tmp_path, monkeypatch):
    rc = M.RunConfig("bitflip_rep_d3", "1", 8e-3, "exact", role="train")
    f1 = sample_features(rc, 25_000, batch_size=10_000, out_dir=tmp_path)
    assert f1.shots == 25_000 and len(f1.intervals) == 3 and len(list(tmp_path.glob("*.npz"))) == 3
    calls = []
    orig = M.run_batch
    monkeypatch.setattr(M, "run_batch", lambda *a, **k: calls.append(1) or orig(*a, **k))
    f2 = sample_features(rc, 25_000, batch_size=10_000, out_dir=tmp_path)
    assert not calls and (f1.key == f2.key).all() and f1.intervals == f2.intervals


def test_steane_pta_trained_table_not_worse_than_textbook_on_pta_shots():
    """Under PTA noise the PTA-trained table (maximum-likelihood per history) is equal or better than the
    training-free textbook decoder; much worse would be a bug. PTA shots come from Stim (fast, validated above)."""
    cc = build_code("steane", "0")
    circ, rec = pta_stim_circuit(cc, 8e-3)
    train = features(cc, sample_clbits(circ, rec, 400_000, cc.n_clbits, seed=21), role="train")
    test = features(cc, sample_clbits(circ, rec, 400_000, cc.n_clbits, seed=22), role="test")
    table = table_decoder(train, TextbookSteane(), 'pta-trained')
    k_text, n, _ = logical_error_rate(test, TextbookSteane())
    k_tab, _, info = logical_error_rate(test, table)
    assert k_text > 1000
    assert k_tab <= k_text + 3 * math.sqrt(k_text), (k_tab, k_text)
    assert k_tab >= 0.5 * k_text                               # and not suspiciously better
    # shots whose history is unseen or an exact tie in training: rare at 4e5 training shots, but not zero at lam = 8e-3
    assert 0.0 < info["fallback_fraction"] < 0.05 and info["n_histories"] <= 2 ** 12


def test_assert_no_overlap_allows_the_same_batch_in_two_feature_views_but_not_partial_overlap():
    from src.decoders.events import Features

    def mk(role, iv):
        return Features(np.zeros((1, 1), np.uint8), np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.uint8),
                        role, iv, 1, "relevant")

    assert_no_overlap([mk("train", [(0, 10), (10, 20)]), mk("train", [(0, 10), (10, 20)])], [mk("test", [(1000, 1010)])])
    with pytest.raises(AssertionError):
        assert_no_overlap([mk("train", [(0, 10)]), mk("train", [(5, 15)])], [mk("test", [(1000, 1010)])])
    with pytest.raises(AssertionError):
        assert_no_overlap([mk("train", [(0, 10)])], [mk("test", [(9, 19)])])


def test_decoder_pair_uses_symmetric_fallbacks_and_identical_features():
    """Decoder effect = exact-trained vs PTA-trained table: same features, same fallback object."""
    for name, state, ref_type in [("steane", "0", TextbookSteane), ("bitflip_rep_d3", "1", MatchingDecoder),
                                  ("phaseflip_rep_d3", "+", MatchingDecoder)]:
        cc = build_code(name, state)
        mk = lambda ch, role: sample_features(M.RunConfig(name, state, 8e-3, ch, role=role), 2_000, out_dir=None)
        pta_tr, ex_tr = mk("pta", "train"), mk("exact", "train")
        assert pta_tr.n_det == ex_tr.n_det and pta_tr.stabs == ex_tr.stabs == "relevant"
        dec = make_decoders(cc, 8e-3, pta_tr, ex_tr)
        assert dec["pta_table"].fallback is dec["exact_table"].fallback is dec["reference"]
        assert isinstance(dec["reference"], ref_type)
        test = mk("exact", "test")
        for key in ("pta_table", "exact_table", "reference"):
            flip, info = dec[key].predict(test)
            assert flip.shape == (2_000,)


def test_bitflip_zero_state_is_noise_free_under_the_exact_channel():
    """|0...0> is a fixed point of exact thermal relaxation: zero syndrome events and zero logical failures
    (T2/T1 <= 1, several lambda, both noise modes), while PTA flips it."""
    for name in ("bitflip_rep_d3", "bitflip_rep_d5", "bitflip_rep_d7"):
        cc = build_code(name, "0")
        for lam in (1e-3, 8e-3, 5e-2):
            for ratio in (0.5, 1.0):
                for mode in ("all_ops", "meas_only"):
                    nc = S.build_noisy_circuit(cc, lam, "exact", mode, ratio)
                    bits = M.simulate(nc, 3_000 if name != "bitflip_rep_d7" else 600, M.batch_seed(f"zero-{name}-{lam}-{ratio}", 0))
                    f = features(cc, bits)
                    assert not f.events.any() and not f.y.any() and not cc.split(bits)[0].any(), (name, lam, ratio, mode)
                    assert not (bits[:, cc.data_bits] != 0).any()
    cc = build_code("bitflip_rep_d3", "0")                           # zero failures through the matching decoder too
    f = features(cc, M.simulate(S.build_noisy_circuit(cc, 5e-2, "exact"), 5_000, 3))
    assert failures(f, MatchingDecoder(cc, 5e-2).predict(f)[0]).sum() == 0
    f_pta = features(cc, M.simulate(S.build_noisy_circuit(cc, 5e-2, "pta"), 5_000, 3))
    assert f_pta.events.any() and f_pta.y.any()                       # whereas PTA does flip it
