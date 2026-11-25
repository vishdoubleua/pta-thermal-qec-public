"""The E1 report generator on a tiny bit-flip d3 case (one lambda, both states, 1000-shot batches)."""
import csv
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from src import campaign as C, runner as R, stats

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("e1_report", ROOT / "scripts" / "e1_report.py")
e1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e1)

LAM = 8e-3


def small_settings(tmp_path):
    return R.Settings(batch_size=1000, shot_cap=4000, training_shots=3000, failure_target=10_000, rounds=3,
                      out_dir=tmp_path, runs_csv=tmp_path / "runs.csv")


def tiny_pairs():
    return [p for p in e1.e1_pairs() if p[0].code == "bitflip_rep_d3" and abs(p[0].lam - LAM) < 1e-12]


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    s = small_settings(tmp_path_factory.mktemp("e1"))
    pairs = tiny_pairs()
    cache = R.GroupCache()
    for ce, cp in pairs:
        for c in (ce, cp):
            R.run_config(c, s, cache, experiment="E1")
    return s, pairs


def test_pairs_cover_every_e1_config_once_in_code_order():
    pairs = e1.e1_pairs()
    e1_cfgs = {c for e, c in C.enumerate_by_experiment() if e == "E1"}
    flat = [c for p in pairs for c in p]
    assert len(flat) == len(set(flat)) == len(e1_cfgs) == 156 and set(flat) == e1_cfgs
    assert all(ce.channel == "exact" and cp.channel == "pta" and ce.state == cp.state and ce.lam == cp.lam
               and ce.code == cp.code for ce, cp in pairs)
    codes = [p[0].code for p in pairs]
    assert [c for i, c in enumerate(codes) if i == 0 or codes[i - 1] != c] == list(e1.CODE_ORDER)
    assert {ce.t2_over_t1 for ce, _ in pairs} == {1.0} and {ce.noise_mode for ce, _ in pairs} == {"all_ops"}


def test_incomplete_pair_refused_and_listed_as_pending(tmp_path):
    ce, cp = tiny_pairs()[0]
    with pytest.raises(RuntimeError, match="not complete"):
        e1.evaluate_pair(ce, cp, small_settings(tmp_path))
    text, done, pending = e1.build_report(small_settings(tmp_path), tiny_pairs(), n_boot=200)
    assert not done and len(pending) == len(tiny_pairs()) and "Pending" in text and "0 of" in text


def test_nonzero_state_matches_runs_csv_and_definitions(finished):
    s, pairs = finished
    ce, cp = next(p for p in pairs if p[0].state == "1")
    r = e1.evaluate_pair(ce, cp, s, n_boot=500)
    rows = {x["channel"] + x["state"]: x for x in map(dict, csv.DictReader(open(s.runs_csv, newline="")))}
    for ch in ("exact", "pta"):
        for t in ("pta_table", "exact_table"):
            assert r["sets"][ch][t].k == int(rows[ch + "1"][f"failures_{t}"])
    p_pta, p_exact = r["sets"]["pta"]["pta_table"], r["sets"]["exact"]["pta_table"]
    assert r["B"].estimate == pytest.approx(math.log10(p_pta.p / p_exact.p)) and not r["B"].paired
    ex = r["sets"]["exact"]
    assert r["D"].estimate == pytest.approx(math.log10(ex["pta_table"].p / ex["exact_table"].p)) and r["D"].paired
    assert not r["zero"]


def test_zero_rate_config_goes_to_its_own_section_with_wilson_bound(finished):
    s, pairs = finished
    text, done, pending = e1.build_report(s, pairs, n_boot=300)
    zero = [r for r in done if r["zero"]]
    assert len(zero) == 1 and zero[0]["config"].state == "0"                    # exact channel on bit-flip |0>: noise-free
    assert zero[0]["B"].estimate is None or zero[0]["D"].estimate is None
    head, zsec = text.split("## Zero-rate configs (B or D not computed)")
    assert "bitflip_rep_d3, |0⟩" not in head and "bitflip_rep_d3, |1⟩" in head   # main tables hold only the computable state
    assert "Wilson 95% upper bound" in zsec and r"\|0⟩" in zsec
    k0 = [x for x in (zero[0]["sets"]["exact"]["pta_table"], zero[0]["sets"]["exact"]["exact_table"]) if x.k == 0]
    assert k0 and f"{k0[0].ci[1]:.5f}" in zsec and k0[0].ci[1] > 0


def test_report_table_content(finished):
    s, pairs = finished
    text, done, pending = e1.build_report(s, pairs, n_boot=300)
    for needle in ("p_exact PTA-tbl", "p_exact exact-tbl", "p_PTA PTA-tbl", "p_PTA exact-tbl", "B 95% CI", "D 95% CI",
                   "low_count", "Definitions", f"{LAM:g}"):
        assert needle in text, needle
    r = next(r for r in done if not r["zero"])
    b = r["B"]
    assert f"{b.estimate:+.3f}" in text and f"{b.ci[0]:+.3f}" in text
    assert f"{r['D'].estimate:+.3f}" in text


def test_csv_long_format_roundtrip(finished, tmp_path):
    s, pairs = finished
    _, done, _ = e1.build_report(s, pairs, n_boot=200)
    out = tmp_path / "e1.csv"
    e1.write_csv(out, done)
    rows = list(csv.DictReader(open(out, newline="", encoding="utf-8")))
    assert len(rows) == len(done) * (6 + 2)                                     # 2 sets x 3 decoders + B + D
    z = [x for x in rows if x["zero"] == "1" and x["kind"] == "B"]
    assert z and all((x["estimate"] == "") == (x["ci_lo"] == "") for x in rows if x["kind"] in ("B", "D"))
    assert {x["kind"] for x in rows} == {"rate", "B", "D"}


def test_effect_formatting_flags_open_ended_and_missing():
    x = np.zeros(2000, bool); x[:5] = True
    y = np.zeros(2000, bool); y[:9] = True
    b = stats.log10_ratio_bootstrap(x, y, paired=False, n_boot=500, seed=1)
    est, ci = e1.fmt_effect(b)
    assert est.startswith(("+", "-")) and ci.startswith("[")
    z = stats.log10_ratio_bootstrap(x, np.zeros(2000, bool), paired=False)
    assert e1.fmt_effect(z) == (f"not computed", "n/a")


def test_b_naive_is_a_scaling_estimate_for_bitflip_one_only():
    assert e1.b_naive("bitflip_rep_d3", "1") == pytest.approx(-math.log10(2) * 2)
    assert e1.b_naive("bitflip_rep_d5", "1") == pytest.approx(-math.log10(2) * 3)
    assert e1.b_naive("bitflip_rep_d7", "1") == pytest.approx(-math.log10(2) * 4)
    assert all(e1.b_naive(c, s) is None for c, s in [("bitflip_rep_d5", "0"), ("phaseflip_rep_d5", "+"), ("steane", "1")])


def test_b_naive_in_csv_and_labelled_in_report(finished, tmp_path):
    s, pairs = finished
    text, done, _ = e1.build_report(s, pairs, n_boot=200)
    assert "B_naive (scaling estimate)" in text and "not a fit" in text and f"{e1.b_naive('bitflip_rep_d3', '1'):+.3f}" in text
    out = tmp_path / "e1.csv"
    e1.write_csv(out, done)
    rows = list(csv.DictReader(open(out, newline="", encoding="utf-8")))
    filled = [x for x in rows if x["b_naive"] != ""]
    assert filled and all(x["kind"] == "B" and x["state"] == "1" for x in filled)
    assert float(filled[0]["b_naive"]) == pytest.approx(e1.b_naive("bitflip_rep_d3", "1"))
