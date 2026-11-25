"""Goodness-of-fit tools for comparing sampled outcome counts with an exactly known distribution."""
from __future__ import annotations

import numpy as np
from scipy import stats


def merge_groups(probs, n, min_expected=5.0):
    """Partition outcomes into cells with expected count >= min_expected.

    Cells with expected count >= min_expected stay alone; all the smaller ones are pooled (in
    ascending order of probability) until the pool reaches min_expected; a pool that never gets
    there is attached to the smallest kept cell. Zero-probability outcomes are dropped.
    Returns a list of index arrays (the partition depends only on probs and n, not on the data).
    """
    probs = np.asarray(probs, float)
    exp = probs * n
    idx = [i for i in np.argsort(exp) if exp[i] > 0]
    keep = [[i] for i in idx if exp[i] >= min_expected]
    small = [i for i in idx if exp[i] < min_expected]
    if small:
        if sum(exp[i] for i in small) >= min_expected or not keep:
            keep.append(small)
        else:
            keep[0] = keep[0] + small
    return [np.array(g) for g in keep]


def grouped(counts, groups):
    counts = np.asarray(counts)
    return np.array([counts[g].sum() for g in groups], float)


def g_statistic(obs, exp):
    obs, exp = np.asarray(obs, float), np.asarray(exp, float)
    nz = obs > 0
    return 2.0 * float((obs[nz] * np.log(obs[nz] / exp[nz])).sum())


def g_test(counts, probs, min_expected=5.0):
    """Likelihood-ratio G-test against `probs` with cells of expected count < 5 merged.
    Returns (G, df, p_asymptotic, groups)."""
    counts = np.asarray(counts)
    n = int(counts.sum())
    groups = merge_groups(probs, n, min_expected)
    exp = np.array([np.asarray(probs)[g].sum() * n for g in groups])
    G = g_statistic(grouped(counts, groups), exp)
    df = len(groups) - 1
    return G, df, float(stats.chi2.sf(G, df)), groups


def mc_multinomial_p(counts, probs, groups, n_sim=20_000, seed=0):
    """Monte Carlo exact multinomial test on the G statistic over the same merged cells: the p-value is
    the fraction of multinomial(n, probs) samples whose G is at least the observed one."""
    counts = np.asarray(counts)
    n = int(counts.sum())
    probs = np.asarray(probs, float)
    exp = np.array([probs[g].sum() * n for g in groups])
    g_obs = g_statistic(grouped(counts, groups), exp)
    rng = np.random.default_rng(seed)
    sims = rng.multinomial(n, probs / probs.sum(), size=n_sim)
    pooled = np.stack([sims[:, g].sum(axis=1) for g in groups], axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pooled > 0, pooled * np.log(pooled / exp), 0.0)
    g_sim = 2.0 * terms.sum(axis=1)
    return (1 + int((g_sim >= g_obs - 1e-12).sum())) / (n_sim + 1), g_obs
