"""E2/E3 report: decision rules on synthetic data, and the plumbing on a tiny real run (bit-flip d3)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from src import runner as R, stats

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("e2e3_report", ROOT / "scripts" / "e2e3_report.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)

N = 400_000


def bits(k, seed):
    x = np.zeros(N, bool)
    x[np.random.default_rng(seed).choice(N, k, replace=False)] = True
    return x


def res(b_target, seed, n_exact=40_000, headline=True):
    """Synthetic result with B close to b_target (p_exact fixed at 1e-1 of N, p_PTA = p_exact * 10**b)."""
    k_exact = n_exact
    k_pta = int(round(k_exact * 10 ** b_target))
    b = stats.log10_ratio_bootstrap(bits(k_pta, seed), bits(k_exact, seed + 1), paired=False, n_boot=2000, seed=seed)
    return {"B": b, "headline": headline}


def test_primary_a_passes_by_factor_two_even_when_cis_do_not_overlap_but_secondary_fails():
    series = {1.0: res(-0.30, 1), 0.5: res(-0.50, 3)}                       # ratio 1.67, narrow CIs, |dB| = 0.2
    v, rows = rp.primary_independence(series)
    assert v is True and rows[0][1] is False and rows[0][2] is True         # no CI overlap, but within factor 2
    v2, rows2 = rp.secondary_independence(series)
    assert v2 is False and rows2[0][1] == pytest.approx(-0.2, abs=0.03)


def test_primary_a_fails_beyond_factor_two_or_with_a_sign_flip():
    assert rp.primary_independence({1.0: res(-0.30, 1), 0.5: res(-0.90, 3)})[0] is False       # ratio 3, no overlap
    assert rp.primary_independence({1.0: res(-0.30, 1), 0.5: res(+0.30, 5)})[0] is False       # sign change
    assert rp.primary_independence({1.0: res(-0.30, 1), 0.5: res(-0.31, 7)})[0] is True        # essentially equal


def test_independence_rules_are_not_testable_without_headline_reference():
    assert rp.primary_independence({1.0: res(-0.3, 1, headline=False), 0.5: res(-0.3, 3)}) == (None, [])
    assert rp.primary_independence({0.5: res(-0.3, 3)}) == (None, [])
    assert rp.secondary_independence({1.0: res(-0.3, 1), 0.5: res(-0.3, 3, headline=False)}) == (None, [])


def test_secondary_a_accepts_small_differences_or_overlap():
    assert rp.secondary_independence({1.0: res(0.02, 1), 0.5: res(0.08, 3), 1.5: res(0.00, 5)})[0] is True   # all within 0.1


def test_variation_rules():
    flat = {1.0: res(0.02, 1, 300), 0.5: res(0.03, 3, 300), 1.5: res(0.01, 5, 300), 2.0: res(0.02, 7, 300)}   # wide CIs, equal B
    varying = {1.0: res(0.02, 1), 0.5: res(0.25, 3), 1.5: res(0.01, 5), 2.0: res(0.30, 7)}
    v, pairs = rp.primary_variation(varying)
    assert v is True and (0.5, 1.5) in pairs and (1.0, 2.0) in pairs
    assert rp.primary_variation(flat)[0] is False
    vs, rows = rp.secondary_variation(varying)
    assert vs is True and any(r == 0.5 and ex for r, _, _, ex in rows)
    assert rows[0][1] == pytest.approx(0.23, abs=0.05) or any(abs(c - 0.23) < 0.05 for _, c, _, _ in rows)
    assert rp.secondary_variation(flat)[0] is False                         # CIs of the differences all cover 0
    assert rp.primary_variation({1.0: res(0.02, 1)}) == (None, [])


def test_mode_check_same_sign_and_factor_two():
    assert rp.mode_check(res(-0.45, 1), res(-0.80, 3)) is True              # ratio 1.8
    assert rp.mode_check(res(-0.20, 1), res(-0.80, 3)) is False             # ratio 4
    assert rp.mode_check(res(+0.40, 1), res(-0.80, 3)) is False             # sign
    assert rp.mode_check(None, res(-0.8, 3)) is None and rp.mode_check(res(-0.4, 1, headline=False), res(-0.8, 3)) is None


def test_seed_is_reproducible_and_distinct_per_setting():
    assert rp.seed_for("a", 1) == rp.seed_for("a", 1) and rp.seed_for("a", 1) != rp.seed_for("a", 2)


# ------------------------------------------------------------------------------------------- tiny real plumbing
def small_settings(tmp_path):
    return R.Settings(batch_size=1000, shot_cap=4000, training_shots=3000, failure_target=10_000, rounds=3,
                      out_dir=tmp_path, runs_csv=tmp_path / "runs.csv")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    s = small_settings(tmp_path_factory.mktemp("e23"))
    cache = R.GroupCache()
    for ratio, chans in ((1.0, ("exact", "pta")), (1.5, ("exact", "pta", "reset"))):
        for ch in chans:
            R.run_config(rp.cfg("bitflip_rep_d3", "1", 8e-3, ch, ratio), s, cache, experiment="E2")
    return s


def test_evaluate_setting_matches_e1_pair_evaluation_and_includes_reset(tiny):
    s = tiny
    r = rp.evaluate_setting("bitflip_rep_d3", "1", 8e-3, 1.5, "all_ops", s, n_boot=300)
    assert r["headline"] and "reset" in r and r["B"].estimate is not None
    direct = rp.e1.evaluate_pair(rp.cfg("bitflip_rep_d3", "1", 8e-3, "exact", 1.5), rp.cfg("bitflip_rep_d3", "1", 8e-3, "pta", 1.5),
                                 s, seed=rp.seed_for("bitflip_rep_d3", "1", 8e-3, 1.5, "all_ops"), n_boot=300)
    assert r["B"].estimate == pytest.approx(direct["B"].estimate) and r["B"].ci == direct["B"].ci
    assert r["reset_vs_exact"].estimate is not None and r["reset"].n == 4000
    no_reset = rp.evaluate_setting("bitflip_rep_d3", "1", 8e-3, 1.0, "all_ops", s, n_boot=300)
    assert "reset" not in no_reset                                         # reset configs exist only for T2/T1 > 1
    assert rp.evaluate_setting("bitflip_rep_d3", "1", 8e-3, 0.5, "all_ops", s, n_boot=300) is None      # incomplete -> None


# ----------------------------------------------------------------------------------------------- summary() numbers
def _rate(k, n=100_000):
    return stats.rate(bits_n(k, n, k))


def bits_n(k, n, seed):
    x = np.zeros(n, bool)
    x[np.random.default_rng(seed).choice(n, k, replace=False)] = True
    return x


def fake_results(reset_sign_ok=True, reset_grows=True):
    """Synthetic complete E2/E3 results: B ~ constant over T2/T1, reset deviation negative (positive for Steane |+>) and growing."""
    res = {}
    seed = [0]

    def eff(b, k_exact=3000):
        seed[0] += 2
        k_pta = int(round(k_exact * 10 ** b))
        return stats.log10_ratio_bootstrap(bits_n(k_pta, N, seed[0]), bits_n(k_exact, N, seed[0] + 1), False, 1000, seed[0])

    for code, state in rp.E2_SERIES:
        for lam in rp.LAMS:
            for ratio in rp.RATIOS:
                b = -0.7 if code == "bitflip_rep_d5" else 0.02
                r = {"B": eff(b), "headline": not (code == "bitflip_rep_d5" and state == "0"),
                     "sets": {"exact": {"pta_table": _rate(1500)}}}
                if code == "bitflip_rep_d5" and state == "0":
                    r["B"] = stats.log10_ratio_bootstrap(bits_n(0, N, 1), bits_n(0, N, 2), False, 100, 1)
                if ratio in rp.RESET_RATIOS:
                    sign = 1 if (code, state) == ("steane", "+") else -1
                    dev = sign * (0.10 if ratio == 1.5 else (0.20 if reset_grows else 0.05))
                    if not reset_sign_ok and (code, state) == ("steane", "0"):
                        dev = -dev
                    r["reset"] = _rate(500)
                    r["reset_vs_exact"] = eff(dev, 1000)
                res[(code, state, lam, ratio, "all_ops")] = r
    for lam in rp.E3_LAMS:
        for code, state in rp.E2_SERIES:
            res.setdefault((code, state, lam, 1.0, "all_ops"), {"B": eff(-0.7 if (code, state) == ("bitflip_rep_d5", "1") else 0.0), "headline": True, "sets": {"exact": {"pta_table": _rate(800)}}})
            res[(code, state, lam, 1.0, "meas_only")] = {"B": eff(-0.65 if (code, state) == ("bitflip_rep_d5", "1") else 0.0),
                                                         "headline": lam >= 2e-3, "sets": {"exact": {"pta_table": _rate(500)}}}
    res[("bitflip_rep_d5", "1", 2e-3, 1.0, "all_ops")]["headline"] = True
    for lam in rp.E3_LAMS:                                                  # bit-flip |1>: all_ops B = -0.7 (E1 value), testable from 2e-3
        a = res[("bitflip_rep_d5", "1", lam, 1.0, "all_ops")]
        a["headline"] = lam >= 2e-3
    return res


def test_summary_counts_and_ranges_on_synthetic_results():
    out = rp.summary(fake_results(), n_boot=500)
    # 8 series: bit-flip |0> (2, no failures) and bit-flip |1> at 1e-3 (not headline in this fixture) are untestable
    assert out["indep_testable"] == 5 and out["indep_untestable"] == 3 and out["indep_held"] == 5
    assert out["var_n"] == 2 and out["var_held"] == 0                       # flat B for Steane |+>
    assert 0 <= out["steane_absB_min"] <= out["steane_absB_max"]             # |B| of the Steane |0>, |1> series
    assert out["secvar_comparisons"] == 6 and out["secvar_expected_by_chance"] == pytest.approx(0.3)
    assert out["secvar_p_at_least_one"] == pytest.approx(1 - 0.95 ** 6)
    assert out["reset_neg_min"] < out["reset_neg_max"] < 0 < out["reset_pos_min"] <= out["reset_pos_max"]
    assert out["mode_testable"] == 3 and out["mode_held"] == 3 and out["mode_untestable"] == 3        # lambda >= 2e-3 testable
    assert out["meas_B_min"] <= out["meas_B_max"] < 0 and 0 < out["meas_ler_fraction_min"] <= out["meas_ler_fraction_max"]
    # p_meas_only / p_all_ops on the exact test set: 500/1500 at lambda = 4e-3 (E2 fixture rate), 500/800 elsewhere
    assert out["meas_ler_fraction_min"] == pytest.approx(500 / 1500) and out["meas_ler_fraction_max"] == pytest.approx(500 / 800)


def test_summary_refuses_reset_statements_the_data_do_not_support():
    with pytest.raises(RuntimeError, match="negative"):
        rp.summary(fake_results(reset_sign_ok=False), n_boot=500)
    with pytest.raises(RuntimeError, match="does not grow"):
        rp.summary(fake_results(reset_grows=False), n_boot=500)
