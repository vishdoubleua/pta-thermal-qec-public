"""The E0 report generator on a tiny Steane case (T2/T1 = 2.0, 1000-shot batches)."""
import importlib.util
import math
from pathlib import Path

import pytest

from src import campaign as C, runner as R, stats

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("e0_report", ROOT / "scripts" / "e0_report.py")
e0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e0)


def small_settings(tmp_path):
    return R.Settings(batch_size=1000, shot_cap=3000, training_shots=2000, failure_target=10_000, rounds=3,
                      out_dir=tmp_path, runs_csv=tmp_path / "runs.csv")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e0")
    s = small_settings(tmp)
    pairs = e0.e0_pairs(states=("0",), lams=(4e-3,))
    cache = R.GroupCache()
    for ce, cp in pairs:
        for c in (ce, cp):
            R.run_config(c, s, cache, experiment="E2")
    return s, pairs


def test_pairs_are_the_twelve_e0_configs_shared_with_e2():
    pairs = e0.e0_pairs()
    assert len(pairs) == 6 and all(ce.channel == "exact" and cp.channel == "pta" for ce, cp in pairs)
    in_campaign = {c for _, c in C.enumerate_by_experiment()}
    assert all(ce in in_campaign and cp in in_campaign for ce, cp in pairs)         # no extra simulation: all are E2 configs
    assert {ce.t2_over_t1 for ce, _ in pairs} == {2.0} and {ce.noise_mode for ce, _ in pairs} == {"all_ops"}


def test_incomplete_configs_are_refused(tmp_path):
    ce, cp = e0.e0_pairs(states=("0",), lams=(4e-3,))[0]
    with pytest.raises(RuntimeError, match="not complete"):
        e0.evaluate_pair(ce, cp, small_settings(tmp_path))


def test_evaluate_pair_matches_runs_csv_counts_and_b_definition(finished):
    s, pairs = finished
    ce, cp = pairs[0]
    r = e0.evaluate_pair(ce, cp, s)
    rows = {(x["channel"]): x for x in map(dict, __import__("csv").DictReader(open(s.runs_csv, newline="")))}
    for ch in ("exact", "pta"):
        sets = r["sets"][ch]["decoders"]
        assert sets["pta_table"].k == int(rows[ch]["failures_pta_table"]) and sets["exact_table"].k == int(rows[ch]["failures_exact_table"])
        assert sets["reference"].k == int(rows[ch]["failures_textbook"]) and sets["pta_table"].n == int(rows[ch]["shots"])
    p_pta, p_exact = r["sets"]["pta"]["decoders"]["pta_table"], r["sets"]["exact"]["decoders"]["pta_table"]
    assert r["B"].estimate == pytest.approx(math.log10(p_pta.p / p_exact.p)) and not r["B"].paired
    assert r["passed"] == (abs(r["B"].estimate) <= 0.1)


def test_report_text_has_all_required_content(finished):
    s, pairs = finished
    text, results, extra = e0.build_report(s, pairs, meas_only=False)
    for needle in ("Gate:", "Criterion", "|B| ≤ 0.1", "95% bootstrap CI", "low_count", "PTA-trained table",
                   "exact-trained table", "failures", "shots", "Wilson", "all_ops", "T2/T1 = 2.0"):
        assert needle in text, needle
    assert ("**PASS**" in text) != ("**FAIL**" in text) and not extra
    b = results[0]["B"]
    assert f"{b.estimate:+.3f}" in text and f"{b.ci[0]:+.3f}" in text
    assert text.count("| exact |") == 3 and text.count("| pta |") == 3             # 3 decoders x 2 test sets


def test_failing_config_triggers_a_meas_only_run_and_section(finished):
    s, pairs = finished
    text, results, extra = e0.build_report(s, pairs, meas_only=True, threshold=0.0)    # impossible threshold: forced FAIL
    assert not results[0]["passed"] and "**Gate: FAIL**" in text
    assert "Failing configs re-run in meas_only mode" in text and len(extra) == 1
    cm = C.CampaignConfig("steane", "0", 4e-3, "exact", 2.0, "meas_only")
    assert R.done_path(s, R.make_run_config(cm, s)).exists()
    assert extra[0]["config"].noise_mode == "meas_only" and "### meas_only" in text
    # meas_only has far fewer channel locations, so its logical error rate is lower than all_ops
    assert extra[0]["sets"]["exact"]["decoders"]["pta_table"].p < results[0]["sets"]["exact"]["decoders"]["pta_table"].p


def test_report_flags_low_counts_and_open_ended_intervals():
    import numpy as np
    x = np.zeros(2000, bool); x[:5] = True
    y = np.zeros(2000, bool); y[:9] = True
    b = stats.log10_ratio_bootstrap(x, y, paired=False, n_boot=2000, seed=1)
    assert b.low_count
    est, ci = e0.fmt_b(b)
    assert est.startswith(("+", "-")) and ci.startswith("[")
    z = stats.log10_ratio_bootstrap(x, np.zeros(2000, bool), paired=False)
    assert "not computed" in e0.fmt_b(z)[0] and e0.fmt_b(z)[1] == "n/a"
