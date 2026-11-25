"""Fast checks of the helpers used by the slow statistical-equivalence tests."""
import numpy as np

from tests.test_equivalence_slow import hist_homogeneity_p, wilson


def test_hist_homogeneity_same_vs_different_distributions():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(128) * 0.3)
    a, b = rng.choice(128, 50_000, p=p), rng.choice(128, 50_000, p=p)
    pv, n = hist_homogeneity_p(a, b)
    assert pv > 1e-3 and n >= 8
    q = p.copy(); q[:8] *= 3; q /= q.sum()
    assert hist_homogeneity_p(a, rng.choice(128, 50_000, p=q))[0] < 1e-6


def test_hist_homogeneity_no_sparse_bins_and_concentrated_cases():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 128, 50_000), rng.integers(0, 128, 50_000)     # every bin >= 10: no pooled column
    pv, n = hist_homogeneity_p(a, b)
    assert n == 128 and 0 < pv <= 1
    pv, n = hist_homogeneity_p(np.zeros(100, int), np.zeros(100, int))     # one bin only
    assert n == 1


def test_wilson_interval():
    lo, hi = wilson(500, 1000)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-3
    lo, hi = wilson(0, 1000)
    assert lo == 0 or lo < 1e-9 and 0 < hi < 0.02


# ------------------------------------------------ G-test and Monte Carlo multinomial test
from tests.stats_tests import g_test, mc_multinomial_p, merge_groups  # noqa: E402


def test_merge_groups_partition_and_threshold():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(128) * 0.2)
    n = 200_000
    groups = merge_groups(p, n)
    flat = np.concatenate(groups)
    assert sorted(flat.tolist()) == [i for i in range(128) if p[i] > 0]          # exact partition
    assert all(p[g].sum() * n >= 5 for g in groups)                               # every cell >= 5 expected
    assert len(groups) < 128 and any(len(g) > 1 for g in groups)                  # something was merged
    # tiny pool is attached to the smallest kept cell instead of forming a cell < 5
    q = np.array([0.5, 0.4999, 1e-6, 1e-6, 0.0]); q /= q.sum()
    g2 = merge_groups(q, 1000)
    assert all(q[g].sum() * 1000 >= 5 for g2_ in [g2] for g in g2_) and len(g2) == 2


def test_g_test_and_mc_agree_and_have_the_right_size():
    rng = np.random.default_rng(11)
    p = rng.dirichlet(np.ones(128) * 0.3)
    n = 50_000
    ps_g, ps_mc = [], []
    for k in range(40):                                         # null: p-values ~ uniform
        counts = rng.multinomial(n, p)
        G, df, pg, groups = g_test(counts, p)
        pm, _ = mc_multinomial_p(counts, p, groups, n_sim=2000, seed=k)
        ps_g.append(pg), ps_mc.append(pm)
    assert 0.3 < np.mean(ps_g) < 0.7 and 0.3 < np.mean(ps_mc) < 0.7
    assert abs(np.mean(np.array(ps_g) < 0.1) - 0.1) < 0.15
    assert np.corrcoef(ps_g, ps_mc)[0, 1] > 0.9                 # same statistic, same answer


def test_g_test_and_mc_detect_a_wrong_distribution():
    rng = np.random.default_rng(5)
    p = rng.dirichlet(np.ones(128) * 0.3)
    q = p.copy(); q[np.argsort(p)[-6:]] *= 1.1; q /= q.sum()      # 10 % shift of the six biggest cells
    counts = rng.multinomial(200_000, q)
    G, df, pg, groups = g_test(counts, p)
    pm, _ = mc_multinomial_p(counts, p, groups, n_sim=2000)
    assert pg < 1e-6 and pm < 1e-3
