"""scripts/mechanism_check.py: decision rules (synthetic) and plumbing (tiny real runs in the new mode)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src import runner as R, stats

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("mechanism_check", ROOT / "scripts" / "mechanism_check.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

N = 400_000


def bits(k, seed):
    x = np.zeros(N, bool)
    x[np.random.default_rng(seed).choice(N, k, replace=False)] = True
    return x


def res(b_target, seed, k_exact=3000, headline=True):
    k_pta = int(round(k_exact * 10 ** b_target))
    return {"B": stats.log10_ratio_bootstrap(bits(k_pta, seed), bits(k_exact, seed + 1), False, 2000, seed), "headline": headline}


def test_the_eight_configs_are_the_preregistered_ones():
    cs = mc.mechanism_configs()
    assert len(cs) == 8 and {c.noise_mode for c in cs} == {"no_final_readout"} and {c.code for c in cs} == {"phaseflip_rep_d3"}
    assert {c.state for c in cs} == {"+", "-"} and {c.lam for c in cs} == {4e-3, 8e-3} and {c.t2_over_t1 for c in cs} == {1.0}
    assert {c.channel for c in cs} == {"exact", "pta"}
    pairs = [(cs[i], cs[i + 1]) for i in range(0, 8, 2)]
    assert all(a.channel == "exact" and b.channel == "pta" and (a.state, a.lam) == (b.state, b.lam) for a, b in pairs)   # adjacent groups


def test_primary_rule_small_difference_or_ci_including_zero():
    near = mc.contrast(res(0.02, 1), res(-0.03, 3))                        # |diff| 0.05 <= 0.1
    assert abs(near.change) < 0.1 and mc.primary_holds(near) is True
    wide = mc.contrast(res(0.30, 1, 30), res(-0.20, 3, 30))                # diff 0.5, but huge CIs include 0? check the CI
    far = mc.contrast(res(0.30, 1), res(-0.12, 3))                         # diff 0.42, narrow CI far from 0
    assert mc.primary_holds(far) is False
    assert (not wide.ci[0] <= 0 <= wide.ci[1]) or mc.primary_holds(wide) is True
    assert mc.primary_holds(None) is None


def test_primary_rule_accepts_a_large_difference_whose_ci_includes_zero():
    a, b = res(0.30, 1, 12), res(-0.12, 3, 12)                              # few failures: very wide intervals
    ch = mc.contrast(a, b)
    assert abs(ch.change) > 0.1 and ch.ci[0] <= 0 <= ch.ci[1] and mc.primary_holds(ch) is True


def test_secondary_rule_is_sign_agreement_of_point_estimates():
    assert mc.secondary_holds(res(0.1, 1), res(0.05, 3)) is True
    assert mc.secondary_holds(res(-0.1, 1), res(-0.05, 3)) is True
    assert mc.secondary_holds(res(0.2, 1), res(-0.1, 3)) is False
    assert mc.secondary_holds(None, res(0.1, 3)) is None


def test_contrast_uses_independent_bootstraps_of_each_state():
    a, b = res(0.20, 1), res(-0.10, 3)
    ch = mc.contrast(a, b)
    assert ch.change == pytest.approx(a["B"].estimate - b["B"].estimate)
    assert mc.seed_for("no_final_readout", "+", 4e-3) != mc.seed_for("no_final_readout", "-", 4e-3)


def small_settings(tmp_path):
    return R.Settings(batch_size=1000, shot_cap=4000, training_shots=3000, failure_target=10_000, rounds=3,
                      out_dir=tmp_path, runs_csv=tmp_path / "runs.csv")


def test_run_and_report_on_tiny_data(tmp_path):
    s = small_settings(tmp_path)
    mc.run(s, log=lambda *_: None)
    cs = mc.mechanism_configs()
    assert all(R.done_path(s, R.make_run_config(c, s)).exists() for c in cs)
    mc.run(s, log=lambda *_: None)                                           # resumable: nothing new
    text, new, base = mc.build_report(s, n_boot=300)
    assert all(v is not None for v in new.values()) and all(v is None for v in base.values())      # E1 baseline not run here
    for needle in ("EXPLORATORY", "PRIMARY", "SECONDARY", "no_final_readout", "pending", "0.004", "0.008"):
        assert needle in text, needle
    assert text.count("**Primary prediction (both λ):") == 1
