"""Statistical equivalence of channel representations in Aer (slow: run with `pytest -m slow`).

Each case simulates Steane |0_L> at lambda = 4e-3 for 5e4 shots with the reference Kraus form
and 5e4 shots with the representation used in experiments (mixture), on independent seeds, and
requires the syndrome-event rates and the logical-bit distribution to agree within confidence
intervals (the superoperator equality of the two forms is checked separately, exactly).
"""
import math

import numpy as np
import pytest
from scipy import stats

from src import scheduler as S, simulator as M
from src.codes import build_code

pytestmark = pytest.mark.slow
SHOTS = 50_000
LAM = 4e-3
Z_CI = 3.29            # 99.9 % Wilson intervals; |z| < 4 for the two-proportion tests


def wilson(k, n, z=Z_CI):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def hist_homogeneity_p(ha, hb, bins=128, min_count=10):
    """Chi-square homogeneity p-value of two integer samples; sparse bins are pooled into one."""
    ca, cb = np.bincount(ha, minlength=bins), np.bincount(hb, minlength=bins)
    keep = (ca + cb) >= min_count
    cols_a, cols_b = list(ca[keep]), list(cb[keep])
    if (~keep).any() and (ca[~keep] + cb[~keep]).sum() > 0:
        cols_a.append(ca[~keep].sum())
        cols_b.append(cb[~keep].sum())
    table = np.array([cols_a, cols_b])
    return stats.chi2_contingency(table)[1], table.shape[1]


def metrics(cc, bits):
    syn, data = cc.split(bits)
    det = syn.copy()
    det[:, 1:] ^= syn[:, :-1]
    final = np.stack([data[:, list(cc.stabilizers[j].support)].sum(1) % 2 for j in cc.final_check_stabs], axis=1)
    last_z = syn[:, -1, cc.final_check_stabs]
    det_all = det.any(axis=(1, 2)) | (final ^ last_z).any(axis=1)
    logical = data[:, list(cc.logical_support)].sum(1) % 2
    hist_key = ((syn[:, -1, :].astype(np.int64) * (1 << np.arange(cc.n_anc))).sum(1) * 2
                + logical.astype(np.int64))
    return {
        "any syndrome bit": syn.any(axis=(1, 2)),
        "any detection event": det_all,
        **{f"round {r} syndrome": syn[:, r, :].any(axis=1) for r in range(cc.rounds)},
        **{f"stabiliser {j} fired": syn[:, :, j].any(axis=1) for j in range(cc.n_anc)},
        "raw logical bit = 1": logical.astype(bool),
    }, hist_key


@pytest.mark.parametrize("channel,ratio", [("exact", 1.0), ("exact", 0.5), ("pta", 1.0)])
def test_kraus_and_mixture_forms_agree_statistically(channel, ratio):
    cc = build_code("steane", "0")
    out = {}
    for form, seed in (("kraus", M.batch_seed("equiv-kraus", 0)), ("auto", M.batch_seed("equiv-mixture", 0))):
        nc = S.build_noisy_circuit(cc, LAM, channel, "all_ops", ratio, form=form)
        out[form] = metrics(cc, M.simulate(nc, SHOTS, seed))
    (ma, ha), (mb, hb) = out["kraus"], out["auto"]
    informative = 0
    for name in ma:
        ka, kb = int(ma[name].sum()), int(mb[name].sum())
        pa, pb = ka / SHOTS, kb / SHOTS
        if not 0.003 < (pa + pb) / 2 < 0.997:        # saturated metric (e.g. "any syndrome bit" at T2<T1)
            print(f"[{channel} T2/T1={ratio}] {name:22s} kraus {pa:.4f}  mixture {pb:.4f}  (saturated, skipped)")
            continue
        informative += 1
        la, ua = wilson(ka, SHOTS)
        lb, ub = wilson(kb, SHOTS)
        pool = (ka + kb) / (2 * SHOTS)
        z = (pa - pb) / math.sqrt(2 * pool * (1 - pool) / SHOTS)
        print(f"[{channel} T2/T1={ratio}] {name:22s} kraus {pa:.4f}  mixture {pb:.4f}  z={z:+.2f}")
        assert max(la, lb) <= min(ua, ub), f"{name}: CIs disjoint ({pa:.4f} vs {pb:.4f})"
        assert abs(z) < 4, f"{name}: z={z:.2f} ({pa:.4f} vs {pb:.4f})"
    assert informative >= 8, f"only {informative} informative metrics"
    # joint distribution of (final-round syndrome, raw logical bit): chi-square homogeneity
    p_val, n_bins = hist_homogeneity_p(ha, hb)
    print(f"[{channel} T2/T1={ratio}] joint (syndrome, logical) chi2 p = {p_val:.3f} over {n_bins} bins")
    assert n_bins >= 8, "histogram too concentrated to be informative"
    assert p_val > 1e-4, f"joint (syndrome, logical) histograms differ: p = {p_val:.2e}"
