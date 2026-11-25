"""Statistics (see docs/conventions.md).

Rates and intervals
  * every rate carries a Wilson 95 % interval (`wilson`, `rate`).
Effects (all are log10 ratios of two rates)
  * channel effect B = log10(p_PTA / p_exact), the Pauli-prior (PTA-trained) decoder decoding the PTA test set and the
    exact test set; the two test sets are independent -> UNPAIRED bootstrap (each resampled independently).
  * decoder effect  = log10(p[PTA-trained table] / p[exact-trained table]) on the SAME exact test shots -> PAIRED
    bootstrap: shots are resampled jointly with both decoders' per-shot failure bits, so the strong agreement of two
    decoders on most shots cancels in the CI.
Bootstrap implementation. The data are 0/1 failure bits, so a bootstrap replicate depends only on counts: resampling
n shots with replacement gives a Binomial(n, p-hat) failure count (one decoder / independent sets) or a multinomial
over the joint bit patterns (paired). `joint_resample_sums` draws exactly that, which is distributionally identical
to resampling shot indices (tested against explicit index resampling) and fast enough for 5e5 shots x thousands of
replicates.
Zero rates. If a point estimate has a zero rate B is NOT computed: the config is flagged and the Wilson upper bound of
the zero rate is reported. A bootstrap replicate with a zero rate is never dropped: it is counted and reported, and it
enters the interval as +inf (denominator rate zero), -inf (numerator rate zero) -- so the interval is honestly
open-ended if more than alpha/2 of the replicates are infinite; a replicate with both rates zero is 0/0 (nan), counted
separately and excluded from the quantiles.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

Z95 = 1.959963984540054
LOW_COUNT = 30        # fewer failures than this: flag the rate (informational; coverage stays nominal, see decisions.md)


# ------------------------------------------------------------------------------- wilson
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (95 % by default)."""
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError(f"k = {k} outside [0, {n}]")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


@dataclass(frozen=True)
class Rate:
    k: int
    n: int
    p: float
    ci: tuple[float, float]               # Wilson 95 %
    upper: float | None                   # Wilson upper bound, reported when k = 0

    @property
    def low_count(self) -> bool:
        return self.k < LOW_COUNT


def rate(bits) -> Rate:
    """Failure rate of a 0/1 (or bool) array with its Wilson interval."""
    b = np.asarray(bits)
    k, n = int(b.sum()), int(b.size)
    ci = wilson(k, n)
    return Rate(k, n, k / n, ci, ci[1] if k == 0 else None)


# ------------------------------------------------------------------ point estimate with zero rule
@dataclass(frozen=True)
class Bias:
    B: float | None                 # None when flagged
    flag: str | None                # None | 'p_exact_zero' | 'p_pta_zero' | 'both_zero'
    p_pta: float
    p_exact: float
    p_pta_ci: tuple[float, float]
    p_exact_ci: tuple[float, float]
    p_exact_upper: float | None     # Wilson upper bound, reported when p_exact = 0
    p_pta_upper: float | None       # Wilson upper bound, reported when p_pta = 0
    low_count: bool = False         # either failure count < LOW_COUNT


def log10_bias(k_pta: int, n_pta: int, k_exact: int, n_exact: int) -> Bias:
    """B = log10(p_PTA / p_exact) with the zero-count rule. Negative B: PTA underestimates the exact LER."""
    p_pta, p_exact = k_pta / n_pta, k_exact / n_exact
    ci_pta, ci_exact = wilson(k_pta, n_pta), wilson(k_exact, n_exact)
    up_exact = ci_exact[1] if k_exact == 0 else None
    up_pta = ci_pta[1] if k_pta == 0 else None
    if k_exact == 0 and k_pta == 0:
        flag = "both_zero"
    elif k_exact == 0:
        flag = "p_exact_zero"
    elif k_pta == 0:
        flag = "p_pta_zero"
    else:
        flag = None
    B = None if flag else math.log10(p_pta / p_exact)
    return Bias(B, flag, p_pta, p_exact, ci_pta, ci_exact, up_exact, up_pta, min(k_pta, k_exact) < LOW_COUNT)


# ------------------------------------------------------------------------------ bootstrap
def joint_resample_sums(columns, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap failure counts under JOINT resampling of shots.

    `columns` = k boolean arrays over the same n shots (one per decoder). Returns an (n_boot, k) integer array: column j
    is the number of failures of decoder j in each replicate, where every replicate resamples the n shots with
    replacement as whole shots (all k bits of a shot travel together). Equivalent to indexing with
    rng.integers(0, n, n), but computed from the counts of the 2^k joint bit patterns.
    """
    cols = [np.asarray(c, dtype=bool) for c in columns]
    n = cols[0].size
    if any(c.size != n for c in cols):
        raise ValueError("columns must cover the same shots")
    k = len(cols)
    if k > 12:
        raise ValueError("too many joint columns")
    pattern = np.zeros(n, dtype=np.int64)
    for j, c in enumerate(cols):
        pattern |= c.astype(np.int64) << j
    counts = np.bincount(pattern, minlength=1 << k)
    draws = rng.multinomial(n, counts / n, size=n_boot)               # (n_boot, 2^k) pattern counts
    bit = np.array([[(p >> j) & 1 for j in range(k)] for p in range(1 << k)], dtype=np.int64)
    return draws @ bit


def _log10_ratio(kx: np.ndarray, nx: int, ky: np.ndarray, ny: int) -> np.ndarray:
    """log10((kx/nx)/(ky/ny)) per replicate: +inf if only the denominator rate is zero, -inf if only the numerator
    rate is zero, nan if both are zero."""
    kx, ky = np.asarray(kx, dtype=float), np.asarray(ky, dtype=float)
    out = np.empty(kx.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:] = np.log10((kx / nx) / (ky / ny))
    out[(ky == 0) & (kx > 0)] = np.inf
    out[(kx == 0) & (ky > 0)] = -np.inf
    out[(kx == 0) & (ky == 0)] = np.nan
    return out


def _percentile_interval(values: np.ndarray, alpha: float) -> tuple[float, float] | None:
    """Percentile bootstrap interval by nearest rank (no interpolation, so +-inf replicates give +-inf bounds
    instead of nan). nan replicates are excluded."""
    v = np.sort(values[~np.isnan(values)])
    m = v.size
    if m == 0:
        return None
    return float(v[int(math.floor(alpha / 2 * (m - 1)))]), float(v[int(math.ceil((1 - alpha / 2) * (m - 1)))])


@dataclass(frozen=True)
class RatioBootstrap:
    estimate: float | None             # log10(p_x / p_y); None when a rate is zero (flagged)
    flag: str | None                   # None | 'p_y_zero' | 'p_x_zero' | 'both_zero'
    x: Rate
    y: Rate
    ci: tuple[float, float] | None     # percentile interval of the replicates, may contain +-inf; None if flagged
    paired: bool
    n_boot: int
    n_zero_x: int                      # replicates whose numerator rate was zero   (counted, never dropped)
    n_zero_y: int                      # replicates whose denominator rate was zero
    n_both_zero: int                   # replicates with both rates zero (0/0)
    replicates: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    @property
    def open_ended(self) -> bool:
        return self.ci is not None and not all(math.isfinite(v) for v in self.ci)

    @property
    def half_width(self) -> float | None:
        return None if self.ci is None else (self.ci[1] - self.ci[0]) / 2

    @property
    def low_count(self) -> bool:
        """Either of the two failure counts is below LOW_COUNT (30)."""
        return self.x.low_count or self.y.low_count

    @property
    def n_zero_replicates(self) -> int:
        return int(self.n_zero_x + self.n_zero_y - self.n_both_zero)

    def as_dict(self) -> dict:
        """JSON-friendly summary (replicates omitted; +-inf bounds become the strings '-inf' / 'inf')."""
        enc = lambda v: v if v is None or math.isfinite(v) else ("inf" if v > 0 else "-inf")
        rate_d = lambda r: {"k": r.k, "n": r.n, "p": r.p, "wilson95": list(r.ci), "wilson_upper_if_zero": r.upper,
                            "low_count": r.low_count}
        return {"estimate": self.estimate, "flag": self.flag, "paired": self.paired, "n_boot": self.n_boot,
                "ci95": None if self.ci is None else [enc(self.ci[0]), enc(self.ci[1])],
                "half_width": self.half_width, "open_ended": self.open_ended, "low_count": self.low_count,
                "n_zero_x": self.n_zero_x, "n_zero_y": self.n_zero_y, "n_both_zero": self.n_both_zero,
                "x": rate_d(self.x), "y": rate_d(self.y)}


def log10_ratio_bootstrap(x, y, paired: bool, n_boot: int = 4000, seed: int = 0, alpha: float = 0.05) -> RatioBootstrap:
    """log10(rate(x) / rate(y)) for two 0/1 failure arrays with a percentile bootstrap interval.

    paired=True : x and y are per-shot failure bits of two decoders on the SAME shots; shots are resampled jointly.
    paired=False: x and y come from independent shot sets (possibly different sizes); each is resampled on its own.
    """
    x, y = np.asarray(x, dtype=bool), np.asarray(y, dtype=bool)
    if paired and x.size != y.size:
        raise ValueError("paired bootstrap needs the same shots: arrays differ in length")
    rx, ry = rate(x), rate(y)
    if rx.k == 0 and ry.k == 0:
        flag = "both_zero"
    elif ry.k == 0:
        flag = "p_y_zero"
    elif rx.k == 0:
        flag = "p_x_zero"
    else:
        flag = None
    if flag:
        return RatioBootstrap(None, flag, rx, ry, None, paired, 0, 0, 0, 0)
    rng = np.random.default_rng(seed)
    if paired:
        sums = joint_resample_sums([x, y], n_boot, rng)
        kx, ky = sums[:, 0], sums[:, 1]
    else:
        kx, ky = rng.binomial(rx.n, rx.p, n_boot), rng.binomial(ry.n, ry.p, n_boot)
    reps = _log10_ratio(kx, rx.n, ky, ry.n)
    return RatioBootstrap(math.log10(rx.p / ry.p), None, rx, ry, _percentile_interval(reps, alpha), paired, n_boot,
                          int((kx == 0).sum()), int((ky == 0).sum()), int(((kx == 0) & (ky == 0)).sum()), reps)


def channel_effect(fail_pta_decoder_on_pta, fail_pta_decoder_on_exact, n_boot: int = 4000, seed: int = 0) -> RatioBootstrap:
    """B = log10(p_PTA / p_exact): the same (Pauli-prior, PTA-trained) decoder on the PTA and on the exact test set.
    The two sets are independent, so each is resampled independently."""
    return log10_ratio_bootstrap(fail_pta_decoder_on_pta, fail_pta_decoder_on_exact, paired=False, n_boot=n_boot, seed=seed)


def decoder_effect(fail_pta_table, fail_exact_table, paired: bool = True, n_boot: int = 4000, seed: int = 0) -> RatioBootstrap:
    """log10(p[PTA-trained table] / p[exact-trained table]) on the same exact test shots; paired bootstrap by default
    (paired=False only to show how much wider the unpaired interval would be)."""
    return log10_ratio_bootstrap(fail_pta_table, fail_exact_table, paired=paired, n_boot=n_boot, seed=seed)


@dataclass(frozen=True)
class EffectChange:
    change: float | None               # effect_b - effect_a, None if either effect is undefined
    ci: tuple[float, float] | None
    n_undefined: int                   # replicates where one of the two effects was undefined (counted, not dropped)
    n_boot: int


def decoder_effect_change(fa_x, fa_y, fb_x, fb_y, n_boot: int = 4000, seed: int = 0, alpha: float = 0.05) -> EffectChange:
    """Change of the decoder effect between two training seeds (a -> b), all four per-shot failure bit arrays on the
    same test shots: effect_a = log10(rate(fa_x)/rate(fa_y)), effect_b likewise; shots resampled jointly, so the
    interval contains test-sampling noise only (the training variance is what the change itself measures)."""
    cols = [np.asarray(c, dtype=bool) for c in (fa_x, fa_y, fb_x, fb_y)]
    n = cols[0].size
    ks = [int(c.sum()) for c in cols]
    if min(ks) == 0:
        return EffectChange(None, None, 0, 0)
    rng = np.random.default_rng(seed)
    s = joint_resample_sums(cols, n_boot, rng)
    ea, eb = _log10_ratio(s[:, 0], n, s[:, 1], n), _log10_ratio(s[:, 2], n, s[:, 3], n)
    with np.errstate(invalid="ignore"):
        diff = eb - ea
    bad = ~np.isfinite(diff)
    ci = _percentile_interval(diff[~bad], alpha)
    est = math.log10(ks[2] / ks[3]) - math.log10(ks[0] / ks[1])
    return EffectChange(est, ci, int(bad.sum()), n_boot)


def effect_difference(a: RatioBootstrap, b: RatioBootstrap, alpha: float = 0.05) -> EffectChange:
    """a - b for two effects that were bootstrapped from INDEPENDENT data (e.g. B of two codes at the same lambda), with
    a percentile interval of the replicate-wise differences. The two bootstraps must have been run with different seeds
    (the same seed would make their resampling noise identical and the interval too narrow) and the same n_boot; a
    replicate where either effect is infinite or undefined is counted in `n_undefined`, not dropped silently."""
    if a.estimate is None or b.estimate is None:
        return EffectChange(None, None, 0, 0)
    if a.replicates.size != b.replicates.size or a.replicates.size == 0:
        raise ValueError("both effects need the same, non-zero number of bootstrap replicates")
    with np.errstate(invalid="ignore"):
        diff = a.replicates - b.replicates
    bad = ~np.isfinite(diff)
    return EffectChange(a.estimate - b.estimate, _percentile_interval(diff[~bad], alpha), int(bad.sum()), int(a.replicates.size))
