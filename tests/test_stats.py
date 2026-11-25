import math

import pytest

from src import stats


def test_wilson_known_values():
    lo, hi = stats.wilson(50, 100)
    assert lo == pytest.approx(0.40383, abs=1e-4) and hi == pytest.approx(0.59617, abs=1e-4)
    lo, hi = stats.wilson(0, 100)                                   # upper bound = z^2 / (n + z^2)
    assert lo == pytest.approx(0.0, abs=1e-15) and hi == pytest.approx(stats.Z95 ** 2 / (100 + stats.Z95 ** 2), abs=1e-12)
    assert hi == pytest.approx(0.03699, abs=1e-4)
    lo, hi = stats.wilson(100, 100)
    assert hi == pytest.approx(1.0, abs=1e-12) and lo == pytest.approx(1 - 0.03699, abs=1e-4)
    assert stats.wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        stats.wilson(5, 3)


def test_wilson_covers_and_shrinks_with_n():
    for k, n in [(3, 50), (40, 400), (400, 4000)]:
        lo, hi = stats.wilson(k, n)
        assert lo < k / n < hi
    w = [stats.wilson(n // 10, n) for n in (100, 1000, 10000)]
    assert w[0][1] - w[0][0] > w[1][1] - w[1][0] > w[2][1] - w[2][0]


def test_bias_sign_and_value():
    b = stats.log10_bias(k_pta=400, n_pta=40_000, k_exact=800, n_exact=40_000)     # PTA underestimates by 2x
    assert b.flag is None and b.B == pytest.approx(math.log10(0.5)) and b.B < 0
    assert b.p_exact_upper is None and b.p_pta_upper is None
    assert b.p_pta_ci[0] < b.p_pta < b.p_pta_ci[1]


def test_bias_not_computed_when_p_exact_is_zero():
    b = stats.log10_bias(k_pta=57, n_pta=500_000, k_exact=0, n_exact=500_000)
    assert b.B is None and b.flag == "p_exact_zero"
    assert b.p_exact == 0.0 and b.p_exact_upper == pytest.approx(stats.wilson(0, 500_000)[1])
    assert 0 < b.p_exact_upper < 1e-5                       # ~ 7.7e-6 at n = 5e5
    assert b.p_pta_upper is None


def test_bias_flags_zero_pta_and_both_zero():
    b = stats.log10_bias(0, 1000, 30, 1000)
    assert b.B is None and b.flag == "p_pta_zero" and b.p_pta_upper == pytest.approx(stats.wilson(0, 1000)[1])
    b = stats.log10_bias(0, 1000, 0, 2000)
    assert b.B is None and b.flag == "both_zero"
    assert b.p_pta_upper == pytest.approx(stats.wilson(0, 1000)[1]) and b.p_exact_upper == pytest.approx(stats.wilson(0, 2000)[1])


# ===================================================================== bootstrap (Step 10)
import numpy as np  # noqa: E402

LN10 = math.log(10)


def bern(rng, n, p):
    return rng.random(n) < p


def test_rate_has_wilson_interval_and_zero_upper_bound():
    r = stats.rate(np.array([1, 0, 0, 0] * 250, dtype=bool))
    assert (r.k, r.n, r.p) == (250, 1000, 0.25) and r.ci == stats.wilson(250, 1000) and r.upper is None
    z = stats.rate(np.zeros(500, dtype=bool))
    assert z.k == 0 and z.upper == pytest.approx(stats.wilson(0, 500)[1]) and z.upper > 0


def test_joint_resampling_matches_explicit_index_resampling():
    """The count-based (multinomial) bootstrap is distributionally identical to resampling shot indices."""
    rng = np.random.default_rng(0)
    n = 3000
    shared = bern(rng, n, 0.08)
    x = shared | bern(rng, n, 0.01)
    y = shared | bern(rng, n, 0.02)
    fast = stats.joint_resample_sums([x, y], 6000, np.random.default_rng(1))
    idx_rng = np.random.default_rng(2)
    slow = np.array([[x[i].sum(), y[i].sum()] for i in (idx_rng.integers(0, n, n) for _ in range(6000))])
    assert fast.shape == slow.shape == (6000, 2)
    assert fast.mean(0) == pytest.approx(slow.mean(0), rel=0.01)
    assert fast.var(0) == pytest.approx(slow.var(0), rel=0.10)
    cf, cs = np.cov(fast.T)[0, 1], np.cov(slow.T)[0, 1]
    assert cf == pytest.approx(cs, rel=0.10) and cf > 0                 # the joint structure (covariance) is kept
    assert fast.mean(0) == pytest.approx([x.sum(), y.sum()], rel=0.01)  # unbiased for the observed counts
    with pytest.raises(ValueError):
        stats.joint_resample_sums([x, y[:-1]], 10, np.random.default_rng(0))


def test_unpaired_bootstrap_interval_matches_delta_method_and_truth():
    rng = np.random.default_rng(3)
    n, px, py = 50_000, 0.02, 0.04
    x, y = bern(rng, n, px), bern(rng, n, py)
    b = stats.log10_ratio_bootstrap(x, y, paired=False, n_boot=6000, seed=1)
    p1, p2 = x.mean(), y.mean()
    se = math.sqrt((1 - p1) / (n * p1) + (1 - p2) / (n * p2)) / LN10    # delta method for log10(p1/p2)
    assert b.estimate == pytest.approx(math.log10(p1 / p2)) and b.flag is None and not b.paired
    assert b.half_width == pytest.approx(1.96 * se, rel=0.08)
    # one dataset misses a 95 % interval 5 % of the time (coverage is tested statistically below); here: within 3 sigma
    assert abs(b.estimate - math.log10(px / py)) < 3 * se
    assert b.n_zero_x == b.n_zero_y == b.n_both_zero == 0 and len(b.replicates) == 6000


def test_bootstrap_interval_has_nominal_coverage():
    rng = np.random.default_rng(4)
    truth, covered, trials = math.log10(0.02 / 0.04), 0, 300
    for t in range(trials):
        x, y = bern(rng, 20_000, 0.02), bern(rng, 20_000, 0.04)
        lo, hi = stats.log10_ratio_bootstrap(x, y, paired=False, n_boot=400, seed=t).ci
        covered += lo <= truth <= hi
    assert 0.91 <= covered / trials <= 0.985, covered / trials          # nominal 0.95, binomial noise ~ +-0.013


def _correlated(rng, n):
    shared = bern(rng, n, 0.05)                                          # both decoders fail on the same hard shots
    return shared | bern(rng, n, 0.004), shared | bern(rng, n, 0.002)


def test_paired_bootstrap_is_narrower_than_unpaired_when_decoders_agree_on_most_shots():
    rng = np.random.default_rng(5)
    a, b = _correlated(rng, 60_000)
    assert (a == b).mean() > 0.99
    paired = stats.decoder_effect(a, b, paired=True, n_boot=6000, seed=1)
    unpaired = stats.decoder_effect(a, b, paired=False, n_boot=6000, seed=1)
    assert paired.estimate == unpaired.estimate and paired.paired and not unpaired.paired
    assert paired.half_width < 0.35 * unpaired.half_width, (paired.half_width, unpaired.half_width)
    # the paired width equals the delta method WITH the covariance, the unpaired one the delta method without it
    n, pa, pb, pab = a.size, a.mean(), b.mean(), (a & b).mean()
    var_paired = ((1 - pa) / (n * pa) + (1 - pb) / (n * pb) - 2 * (pab - pa * pb) / (n * pa * pb)) / LN10 ** 2
    var_unpaired = ((1 - pa) / (n * pa) + (1 - pb) / (n * pb)) / LN10 ** 2
    assert paired.half_width == pytest.approx(1.96 * math.sqrt(var_paired), rel=0.10)
    assert unpaired.half_width == pytest.approx(1.96 * math.sqrt(var_unpaired), rel=0.10)


def test_identical_decoders_give_exactly_zero_effect_and_zero_width_when_paired():
    rng = np.random.default_rng(6)
    a = bern(rng, 20_000, 0.03)
    paired = stats.decoder_effect(a, a.copy(), paired=True, n_boot=500)
    assert paired.estimate == 0.0 and paired.ci == (0.0, 0.0) and paired.half_width == 0.0
    assert stats.decoder_effect(a, a.copy(), paired=False, n_boot=500).half_width > 0.01


def test_paired_bootstrap_requires_the_same_shots():
    with pytest.raises(ValueError):
        stats.decoder_effect(np.zeros(10, bool), np.zeros(11, bool), paired=True)
    stats.log10_ratio_bootstrap(np.ones(10, bool), np.ones(11, bool), paired=False, n_boot=10)   # unpaired may differ


def test_effect_definitions_signs_and_known_values():
    rng = np.random.default_rng(7)
    # channel effect: PTA decoder on PTA shots (p = 0.01) vs on exact shots (p = 0.03): PTA underestimates, B < 0
    on_pta, on_exact = bern(rng, 200_000, 0.01), bern(rng, 300_000, 0.03)         # different sizes are fine
    ce = stats.channel_effect(on_pta, on_exact, n_boot=2000)
    assert ce.estimate == pytest.approx(math.log10(1 / 3), abs=0.03) and ce.estimate < 0 and not ce.paired
    assert ce.ci[0] < math.log10(1 / 3) < ce.ci[1]
    # decoder effect: PTA-trained table fails on 20 %, exact-trained on 10 % of the same shots: +log10(2) = exact helps
    a = bern(rng, 100_000, 0.2)
    b = a & bern(rng, 100_000, 0.5)                                                # b fails on half of a failures
    de = stats.decoder_effect(a, b, n_boot=2000)
    assert de.estimate == pytest.approx(math.log10(2), abs=0.02) and de.estimate > 0 and de.paired


def test_bootstrap_is_deterministic_per_seed():
    rng = np.random.default_rng(8)
    x, y = bern(rng, 5000, 0.05), bern(rng, 5000, 0.07)
    r1, r2 = stats.log10_ratio_bootstrap(x, y, False, 500, seed=3), stats.log10_ratio_bootstrap(x, y, False, 500, seed=3)
    r3 = stats.log10_ratio_bootstrap(x, y, False, 500, seed=4)
    assert (r1.replicates == r2.replicates).all() and r1.ci == r2.ci and (r1.replicates != r3.replicates).any()


# ------------------------------------------------------------------------------- zero rates
def test_point_estimate_with_a_zero_rate_is_flagged_not_computed():
    rng = np.random.default_rng(9)
    some, none = bern(rng, 5000, 0.05), np.zeros(5000, dtype=bool)
    b = stats.log10_ratio_bootstrap(some, none, paired=False)
    assert b.estimate is None and b.flag == "p_y_zero" and b.ci is None and b.y.upper == pytest.approx(stats.wilson(0, 5000)[1])
    b = stats.log10_ratio_bootstrap(none, some, paired=True)
    assert b.estimate is None and b.flag == "p_x_zero" and b.x.upper > 0 and b.n_boot == 0
    b = stats.log10_ratio_bootstrap(none, none.copy(), paired=True)
    assert b.flag == "both_zero" and b.estimate is None and b.x.upper > 0 and b.y.upper > 0


def test_replicates_with_a_zero_rate_are_counted_reported_and_enter_the_interval():
    x = np.zeros(100, dtype=bool); x[:3] = True                              # 3 / 100
    y = np.zeros(100, dtype=bool); y[:50] = True
    n_boot = 20_000
    b = stats.log10_ratio_bootstrap(x, y, paired=False, n_boot=n_boot, seed=2)
    assert b.flag is None and len(b.replicates) == n_boot                    # nothing dropped
    p0 = 0.97 ** 100                                                          # P(a replicate has zero failures)
    assert abs(b.n_zero_x - p0 * n_boot) < 5 * math.sqrt(n_boot * p0 * (1 - p0))
    assert b.n_zero_y == 0 and b.n_both_zero == 0
    assert b.n_zero_x == int(np.isneginf(b.replicates).sum())                # numerator rate zero -> -inf
    assert b.open_ended and b.ci[0] == -math.inf and math.isfinite(b.ci[1]) # 4.8 % > 2.5 %: open-ended below


def test_both_zero_replicates_are_nan_and_counted_separately():
    x = np.zeros(100, dtype=bool); x[:2] = True
    y = np.zeros(100, dtype=bool); y[:2] = True
    b = stats.log10_ratio_bootstrap(x, y, paired=False, n_boot=20_000, seed=3)
    assert b.n_both_zero == int(np.isnan(b.replicates).sum()) > 100
    assert b.n_zero_x >= b.n_both_zero and b.n_zero_y >= b.n_both_zero
    assert b.n_zero_replicates == b.n_zero_x + b.n_zero_y - b.n_both_zero
    assert int(np.isposinf(b.replicates).sum()) == b.n_zero_y - b.n_both_zero
    assert int(np.isneginf(b.replicates).sum()) == b.n_zero_x - b.n_both_zero
    assert np.isfinite(b.replicates).sum() + np.isinf(b.replicates).sum() + np.isnan(b.replicates).sum() == 20_000


def test_paired_replicates_with_zero_rate_are_counted_too():
    x = np.zeros(80, dtype=bool); x[:2] = True
    y = np.zeros(80, dtype=bool); y[1:6] = True                                # overlapping: shot 1 fails for both
    b = stats.log10_ratio_bootstrap(x, y, paired=True, n_boot=20_000, seed=4)
    assert b.n_zero_x > 0 and b.n_zero_y > 0 and len(b.replicates) == 20_000
    assert b.n_zero_x == int(np.isneginf(b.replicates).sum()) + b.n_both_zero


def test_well_measured_rates_have_no_zero_replicates_and_finite_interval():
    rng = np.random.default_rng(11)
    b = stats.log10_ratio_bootstrap(bern(rng, 50_000, 0.02), bern(rng, 50_000, 0.04), False, 2000, seed=1)
    assert b.n_zero_replicates == 0 and not b.open_ended


# ------------------------------------------------------------- change of the effect between seeds
def test_decoder_effect_change_known_answer():
    n = 10_000

    def arr(k):
        a = np.zeros(n, dtype=bool)
        a[:k] = True
        return a

    same = stats.decoder_effect_change(arr(2000), arr(1000), arr(2000), arr(1000), n_boot=500)
    assert same.change == 0.0 and same.ci == (0.0, 0.0) and same.n_undefined == 0
    ch = stats.decoder_effect_change(arr(2000), arr(1000), arr(3000), arr(1000), n_boot=2000, seed=1)
    assert ch.change == pytest.approx(math.log10(1.5)) and ch.ci[0] < ch.change < ch.ci[1] and ch.n_undefined == 0
    zero = stats.decoder_effect_change(arr(0), arr(1000), arr(3000), arr(1000))
    assert zero.change is None and zero.ci is None


# ------------------------------------------------------------------------------ low_count flag
def test_low_count_flag_threshold_and_propagation():
    assert stats.LOW_COUNT == 30
    mk = lambda k, n=10_000: np.arange(n) < k
    assert not stats.rate(mk(30)).low_count and stats.rate(mk(29)).low_count and stats.rate(mk(0)).low_count
    ok = stats.log10_ratio_bootstrap(mk(400), mk(800), False, 200)
    assert not ok.low_count and not ok.as_dict()["low_count"]
    low = stats.log10_ratio_bootstrap(mk(29), mk(800), False, 200)
    assert low.low_count and low.as_dict()["low_count"] and low.as_dict()["x"]["low_count"] and not low.as_dict()["y"]["low_count"]
    assert stats.log10_ratio_bootstrap(mk(400), mk(10), True, 200).low_count                  # either rate
    flagged_zero = stats.log10_ratio_bootstrap(mk(50), mk(0), False)                          # zero rate: flagged AND low count
    assert flagged_zero.flag == "p_y_zero" and flagged_zero.low_count
    assert stats.log10_bias(400, 10_000, 800, 10_000).low_count is False
    assert stats.log10_bias(400, 10_000, 29, 10_000).low_count is True
    assert stats.log10_bias(29, 10_000, 800, 10_000).low_count is True


def test_percentile_bootstrap_coverage_stays_nominal_down_to_few_failures():
    """Why low_count is informational: coverage of the 95 % interval on log10(p_x/p_y) does not degrade at ~10-40
    failures (scan of 3000 datasets per setting gave 0.943-0.962 from ~400 down to ~4 failures)."""
    rng = np.random.default_rng(21)
    truth, covered, trials = math.log10(0.02 / 0.04), 0, 400
    for t in range(trials):
        x, y = rng.random(1000) < 0.02, rng.random(1000) < 0.04                               # ~20 / ~40 failures
        lo, hi = stats.log10_ratio_bootstrap(x, y, paired=False, n_boot=300, seed=t).ci
        covered += lo <= truth <= hi
    assert 0.92 <= covered / trials <= 0.985, covered / trials


# ------------------------------------------------------------ difference of two independently bootstrapped effects
def _bits(n, k, seed):
    x = np.zeros(n, bool)
    x[np.random.default_rng(seed).choice(n, k, replace=False)] = True
    return x


def test_effect_difference_is_the_difference_of_estimates_with_a_covering_interval():
    n = 200_000
    a = stats.log10_ratio_bootstrap(_bits(n, 4000, 1), _bits(n, 2000, 2), False, 4000, seed=11)      # B = +0.301
    b = stats.log10_ratio_bootstrap(_bits(n, 3000, 3), _bits(n, 2000, 4), False, 4000, seed=12)      # B = +0.176
    d = stats.effect_difference(a, b)
    assert d.change == pytest.approx(a.estimate - b.estimate) and d.n_boot == 4000 and d.n_undefined == 0
    assert d.ci[0] < d.change < d.ci[1] and d.ci[0] > 0                           # 0.125 away from 0 by far more than the noise
    # width: variances add for independent effects
    sd = lambda r: (r.ci[1] - r.ci[0]) / 3.92
    assert (d.ci[1] - d.ci[0]) / 3.92 == pytest.approx(math.hypot(sd(a), sd(b)), rel=0.15)


def test_effect_difference_with_the_same_seed_would_be_too_narrow_so_seeds_must_differ():
    n = 100_000
    xa, ya, xb, yb = _bits(n, 3000, 1), _bits(n, 1500, 2), _bits(n, 3000, 3), _bits(n, 1500, 4)
    same = stats.effect_difference(stats.log10_ratio_bootstrap(xa, ya, False, 4000, seed=5),
                                   stats.log10_ratio_bootstrap(xb, yb, False, 4000, seed=5))
    diff = stats.effect_difference(stats.log10_ratio_bootstrap(xa, ya, False, 4000, seed=5),
                                   stats.log10_ratio_bootstrap(xb, yb, False, 4000, seed=6))
    assert (same.ci[1] - same.ci[0]) < 0.3 * (diff.ci[1] - diff.ci[0])               # identical noise cancels: wrongly narrow


def test_effect_difference_undefined_and_mismatched_inputs():
    n = 20_000
    ok = stats.log10_ratio_bootstrap(_bits(n, 400, 1), _bits(n, 300, 2), False, 500, seed=1)
    zero = stats.log10_ratio_bootstrap(_bits(n, 0, 1), _bits(n, 300, 2), False, 500, seed=1)
    assert stats.effect_difference(ok, zero).change is None
    short = stats.log10_ratio_bootstrap(_bits(n, 400, 1), _bits(n, 300, 2), False, 300, seed=1)
    with pytest.raises(ValueError):
        stats.effect_difference(ok, short)
