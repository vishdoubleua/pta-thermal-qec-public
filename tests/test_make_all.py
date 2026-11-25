"""scripts/make_all.py: LaTeX result macros come from the saved runs and agree with the E0 report."""
import importlib.util
import re
from pathlib import Path

import pytest

from src import runner as R

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ma, e0 = load("make_all"), load("e0_report")
BS = chr(92)


def small_settings(tmp_path):
    return R.Settings(batch_size=1000, shot_cap=3000, training_shots=2000, failure_target=10_000, rounds=3,
                      out_dir=tmp_path, runs_csv=tmp_path / "runs.csv")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    s = small_settings(tmp_path_factory.mktemp("ma"))
    pairs = e0.e0_pairs(states=("0",), lams=(4e-3,))
    cache = R.GroupCache()
    for ce, cp in pairs:
        for c in (ce, cp):
            R.run_config(c, s, cache, experiment="E2")
    return s, pairs


def test_tex_number_uses_signed_math_minus_and_handles_infinity():
    assert ma.tex_number(0.0384) == "$+0.038$" and ma.tex_number(-0.0171) == "$-0.017$"
    assert ma.tex_number(float("inf")) == "$+" + BS + "infty$" and ma.tex_number(float("-inf")) == "$-" + BS + "infty$"


def test_macros_match_evaluate_pair_and_render_valid_latex(finished, tmp_path):
    s, pairs = finished
    macros = ma.e0_macros(s, pairs)
    r = e0.evaluate_pair(*pairs[0], s)
    b = r["B"]
    assert macros["EzeroBZeroLamFourEst"] == f"${b.estimate:+.3f}$"
    assert macros["EzeroBZeroLamFourLo"] == f"${b.ci[0]:+.3f}$" and macros["EzeroBZeroLamFourHi"] == f"${b.ci[1]:+.3f}$"
    assert macros["EzeroNConfigs"] == "1" and macros["EzeroNPass"] == str(int(r["passed"])) and macros["EzeroThreshold"] == "0.1"
    out = tmp_path / "gen" / "results_macros.tex"
    ma.write_macros(out, macros)                                              # creates the missing directory
    text = out.read_text(encoding="utf-8")
    names = re.findall(BS + BS + "newcommand" + BS + "{" + BS + BS + "([A-Za-z]+)" + BS + "}", text)
    assert sorted(names) == sorted(macros) and len(set(names)) == len(names)   # letters only, no duplicates
    assert text.count(BS + "newcommand") == len(macros) and "DO NOT EDIT" in text


def test_incomplete_runs_are_refused(tmp_path):
    with pytest.raises(RuntimeError, match="not complete"):
        ma.e0_macros(small_settings(tmp_path), e0.e0_pairs(states=("0",), lams=(4e-3,)))


def raw_data_complete() -> bool:
    """True only if every completed configuration has its first saved test batch (the .npz data are not distributed)."""
    raw = ROOT / "results" / "raw"
    markers = list(raw.glob("*.done.json"))
    return bool(markers) and all((raw / (m.name.split(".")[0] + "_b00000.npz")).exists() for m in markers)


def test_real_e0_macros_equal_the_committed_e0_report():
    """The six headline B values in the macros are the numbers of results/processed/E0_report.md (same seed)."""
    report = ROOT / "results" / "processed" / "E0_report.md"
    if not report.exists() or not (ROOT / "results" / "raw" / "runs.csv").exists() or not raw_data_complete():
        pytest.skip("E0 results or the raw syndrome data (results/raw/*.npz) not present")
    macros = ma.e0_macros(R.Settings.from_common())
    assert len([k for k in macros if k.startswith("EzeroB")]) == 18 and macros["EzeroNPass"] == macros["EzeroNConfigs"] == "6"
    text = report.read_text(encoding="utf-8")
    for state, name in (("0", "Zero"), ("1", "One"), ("+", "Plus")):
        for lam, lname in ((1e-3, "LamOne"), (4e-3, "LamFour")):
            est = macros[f"EzeroB{name}{lname}Est"].strip("$")
            lo, hi = (macros[f"EzeroB{name}{lname}{k}"].strip("$") for k in ("Lo", "Hi"))
            line = next(l for l in text.splitlines() if l.startswith(f"| {BS}|{state}⟩ | {lam:g} | {est} |"))
            assert f"[{lo}, {hi}]" in line


# ------------------------------------------------------------------- helper formats and the extended E1 macros
def test_pct_change_and_tex_lam_formats():
    assert ma.pct_change(0.011) == "3" and ma.pct_change(0.044) == "11" and ma.pct_change(0.1) == "26"
    assert ma.pct_change(-0.1) == "-21" and ma.pct_change(0.0) == "0"
    assert ma.tex_lam(4e-3) == "$4" + BS + "times10^{-3}$" and ma.tex_lam(1e-3) == "$10^{-3}$"
    assert ma.tex_lam(2.5e-4) == "$2.5" + BS + "times10^{-4}$" and ma.tex_lam(8e-3) == "$8" + BS + "times10^{-3}$"


def _rows_for_offsets(low_d7=False, zero_d5=False):
    """Synthetic E1 summary: bit-flip |1> at d = 3, 5, 7 for lambda 4e-3 and 8e-3, plus bit-flip |0> zero-rate pairs."""
    import math as m
    rows = []
    bn = {3: -m.log10(2) * 2, 5: -m.log10(2) * 3, 7: -m.log10(2) * 4}
    est = {(4e-3, 3): -0.5, (4e-3, 5): -0.76, (4e-3, 7): -1.05, (8e-3, 3): -0.45, (8e-3, 5): -0.7, (8e-3, 7): -0.88}
    for (lam, d), e in est.items():
        low = int(low_d7 and d == 7 and lam == 4e-3)
        z = int(zero_d5 and d == 5 and lam == 8e-3)
        rows.append([f"bitflip_rep_d{d}", "1", lam, "B", "", "", "", "", e, e - 0.05, e + 0.06, low, z, bn[d]])
        rows.append([f"bitflip_rep_d{d}", "1", lam, "D", "", "", "", "", 0.1, 0.05, 0.15, low, z, ""])
    for d in (3, 5, 7):                      # |0>: zero under the exact channel; the PTA predicts failures except at d = 7
        rows.append([f"bitflip_rep_d{d}", "0", 4e-3, "B", "", "", "", "", "", "", "", 1, 1, ""])
        rows.append([f"bitflip_rep_d{d}", "0", 4e-3, "D", "", "", "", "", "", "", "", 1, 1, ""])
        for ch, k in (("exact", 0), ("pta", 0 if d == 7 else 50)):
            rows.append([f"bitflip_rep_d{d}", "0", 4e-3, "rate", ch, "pta_table", k, 500000, k / 5e5, 0, 1e-5, 1, 1, ""])
    return rows


def _write_csv(path, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code", "state", "lam", "kind", "set", "decoder", "failures", "shots", "estimate", "ci_lo", "ci_hi",
                    "low_count", "zero", "b_naive"])
        w.writerows(rows)


def test_offset_and_naive_macros_are_measured_minus_naive_with_shifted_ci(tmp_path):
    import math as m
    p = tmp_path / "e1.csv"
    _write_csv(p, _rows_for_offsets())
    o = ma.e1_macros(p)
    bn5 = -m.log10(2) * 3
    assert o["EoneBnaiveDFive"] == f"${bn5:+.3f}$" and o["EoneBnaiveSlope"] == "0.30" and o["EoneBnaiveInc"] == f"${-m.log10(2):+.3f}$"
    assert o["EoneOffLamFourDFiveEst"] == f"${-0.76 - bn5:+.3f}$"
    assert o["EoneOffLamFourDFiveLo"] == f"${-0.81 - bn5:+.3f}$" and o["EoneOffLamFourDFiveHi"] == f"${-0.70 - bn5:+.3f}$"
    offs4 = [-0.5 + 2 * m.log10(2), -0.76 - bn5, -1.05 + 4 * m.log10(2)]
    assert o["EoneOffLamFourMin"] == f"${min(offs4):+.3f}$" and o["EoneOffLamFourMax"] == f"${max(offs4):+.3f}$"
    assert "EoneOffLamEightDSevenEst" in o and "EoneOffLamEightMin" in o


def test_offsets_refuse_non_headline_configs(tmp_path):
    p = tmp_path / "e1.csv"
    _write_csv(p, _rows_for_offsets(low_d7=True))
    with pytest.raises(RuntimeError, match="not a headline config"):
        ma.e1_macros(p)
    _write_csv(p, _rows_for_offsets(zero_d5=True))
    with pytest.raises(RuntimeError, match="not a headline config"):
        ma.e1_macros(p)


def test_zero_failure_counts_and_largest_config_macros(tmp_path):
    p = tmp_path / "e1.csv"
    _write_csv(p, _rows_for_offsets())
    o = ma.e1_macros(p)
    assert o["EoneNZeroBitflipZero"] == "3" and o["EoneNZeroBitflipExactNone"] == "3"
    assert o["EoneNZeroPtaPredicted"] == "2" and o["EoneNZeroPtaNone"] == "1" and o["EoneNZeroOther"] == "0"
    assert o["EoneNConfigs"] == str(2 * 9) and o["EoneNPairsBDefined"] == "6" and o["EoneNPairsLowCount"] == "0"
    assert o["EoneBLargestEst"] == "$-1.050$" and o["EoneBLargestDist"] == "7" and o["EoneBLargestLamTex"] == "$4" + BS + "times10^{-3}$"
    assert o["EoneBLargestFactor"] == "11" and o["EoneDLargestReduction"] == str(int(__import__("math").floor((1 - 10 ** -0.1) * 100 + 0.5)))
    assert o["EoneBMinBitflip"] == "$-1.050$" and o["EoneBMaxBitflip"] == "$-0.450$"


def test_real_e1_macros_match_independent_pandas_calculation():
    import math as m
    import pandas as pd
    csv_file = ROOT / "results" / "processed" / "E1_summary.csv"
    if not csv_file.exists():
        pytest.skip("E1 summary not present")
    df = pd.read_csv(csv_file, dtype={"state": str})
    o = ma.e1_macros(csv_file)
    b = df[df.kind == "B"]
    assert o["EoneNPairsBDefined"] == str(int(b.estimate.notna().sum()))
    assert int(o["EoneNPairsBDefined"]) == int(o["EoneNPairsHeadline"]) + int(o["EoneNPairsLowCount"])          # 54 = 47 + 7
    assert int(o["EoneNZeroBitflipZero"]) + int(o["EoneNZeroOther"]) == int(o["EoneNPairsZero"])
    assert int(o["EoneNZeroPtaPredicted"]) + int(o["EoneNZeroPtaNone"]) == int(o["EoneNZeroBitflipZero"])
    row = lambda code, lam: b[(b.code == code) & (b.state == "1") & ((b.lam - lam).abs() < 1e-12)].iloc[0]
    for lam, ln in ((4e-3, "LamFour"), (8e-3, "LamEight")):
        for d, dn in ((3, "DThree"), (5, "DFive"), (7, "DSeven")):
            r = row(f"bitflip_rep_d{d}", lam)
            assert o[f"EoneOff{ln}{dn}Est"] == f"${r.estimate + m.log10(2) * (d + 1) / 2:+.3f}$"


@pytest.mark.slow
def test_real_increment_macros_agree_with_the_summary_and_have_quadrature_width():
    """B(d5)-B(d3) and B(d7)-B(d5) at lambda = 4e-3 (recomputed from the saved batches, independent seeds)."""
    import math as m
    import pandas as pd
    csv_file = ROOT / "results" / "processed" / "E1_summary.csv"
    if not csv_file.exists() or not (ROOT / "results" / "raw" / "runs.csv").exists() or not raw_data_complete():
        pytest.skip("E1 results or the raw syndrome data (results/raw/*.npz) not present")
    df = pd.read_csv(csv_file, dtype={"state": str})
    b = df[(df.kind == "B") & (df.state == "1") & ((df.lam - 4e-3).abs() < 1e-12)].set_index("code")
    o = ma.e1_increment_macros(R.Settings.from_common())
    num = lambda s: float(s.strip("$"))
    for hi, lo, name in (("bitflip_rep_d5", "bitflip_rep_d3", "DThreeToFive"), ("bitflip_rep_d7", "bitflip_rep_d5", "DFiveToSeven")):
        est, ci_lo, ci_hi = (num(o[f"EoneIncLamFour{name}{k}"]) for k in ("Est", "Lo", "Hi"))
        assert est == pytest.approx(b.loc[hi, "estimate"] - b.loc[lo, "estimate"], abs=6e-4)     # same point estimates as the CSV
        assert ci_lo < est < ci_hi
        hw = lambda c: (b.loc[c, "ci_hi"] - b.loc[c, "ci_lo"]) / 2
        assert (ci_hi - ci_lo) / 2 == pytest.approx(m.hypot(hw(hi), hw(lo)), rel=0.25)          # independent effects: add in quadrature


# ------------------------------------------------------------------ phase-flip state macros and the compile step
def _phase_rows(plus_est=(0.30, 0.25), minus_est=(-0.10, -0.20), minus_ci_zero=False):
    rows = []
    for st, ests in (("+", plus_est), ("-", minus_est)):
        for code, e in zip(("phaseflip_rep_d3", "phaseflip_rep_d5"), ests):
            lo, hi = (e - 0.3, e + 0.3) if (st == "-" and minus_ci_zero) else (e - 0.05, e + 0.05)
            rows.append([code, st, 4e-3, "B", "", "", "", "", e, lo, hi, 0, 0, ""])
            rows.append([code, st, 4e-3, "D", "", "", "", "", 0.01, 0.0, 0.02, 0, 0, ""])
    return rows


def test_phaseflip_state_macros(tmp_path):
    p = tmp_path / "e1.csv"
    _write_csv(p, _phase_rows(minus_ci_zero=True))
    o = ma.e1_macros(p)
    assert o["EonePhaseflipPlusBMin"] == "$+0.250$" and o["EonePhaseflipPlusBMax"] == "$+0.300$"
    assert o["EonePhaseflipMinusBMin"] == "$-0.200$" and o["EonePhaseflipMinusBMax"] == "$-0.100$"
    assert o["EonePhaseflipPlusN"] == "2" and o["EonePhaseflipPlusNIncl"] == "0" and o["EonePhaseflipMinusNIncl"] == "2"
    assert o["EonePhaseflipPlusDThreeFactor"] == "2.0" and o["EonePhaseflipPlusDFiveFactor"] == "1.8"        # 10**0.30, 10**0.25
    assert o["EonePhaseflipMinusDThreeFactor"] == "1.3" and o["EonePhaseflipMinusDFiveFactor"] == "1.6"      # 10**0.10, 10**0.20


def test_phaseflip_macros_refuse_a_state_whose_b_changes_sign(tmp_path):
    p = tmp_path / "e1.csv"
    _write_csv(p, _phase_rows(plus_est=(0.30, -0.05)))
    with pytest.raises(RuntimeError, match="one sign"):
        ma.e1_macros(p)


def test_parse_tex_log_judges_only_the_last_pass():
    first = "LaTeX Warning: Citation `garner2026' on page 1 undefined on input line 57.\nLaTeX Warning: Reference `fig:ler' on page 2 undefined on input line 9."
    final_ok = "Overfull " + BS + "hbox (40.08pt too wide) in paragraph at lines 163--172\n"
    log = first + "\nnote: Rerunning TeX because \"main.aux\" changed ...\n" + final_ok
    s = ma.parse_tex_log(log)
    assert s["undefined"] == [] and s["errors"] == [] and s["overfull"] == ["40.08"]
    bad = first + "\nnote: Rerunning TeX because \"main.aux\" changed ...\n" + first + "\n! Undefined control sequence.\n"
    s = ma.parse_tex_log(bad)
    assert sorted(s["undefined"]) == ["fig:ler", "garner2026"] and s["errors"] == ["! Undefined control sequence."]
    assert ma.parse_tex_log(first)["undefined"] == ["garner2026", "fig:ler"]                    # single pass: taken as final


def tex_doc(body):
    return BS + "documentclass{article}" + BS + "begin{document}" + body + BS + "end{document}"


def test_compile_requires_tectonic(monkeypatch, tmp_path):
    monkeypatch.setattr(ma, "find_tectonic", lambda: None)
    (tmp_path / "x.tex").write_text(tex_doc("x"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Tectonic not found"):
        ma.compile_paper(tmp_path / "x.tex")


needs_tectonic = pytest.mark.skipif(ma.find_tectonic() is None, reason="Tectonic not installed")


@needs_tectonic
@pytest.mark.slow
def test_compile_paper_builds_the_real_manuscript_without_problems():
    summary = ma.compile_paper(log=lambda *_: None)
    assert summary["errors"] == [] and summary["undefined"] == []
    assert (ROOT / "paper" / "build" / "main.pdf").stat().st_size > 50_000


@needs_tectonic
@pytest.mark.slow
def test_compile_paper_fails_loudly_on_a_broken_document(tmp_path):
    (tmp_path / "bad.tex").write_text(tex_doc(BS + "nosuchmacro"), encoding="utf-8")
    with pytest.raises(RuntimeError):
        ma.compile_paper(tmp_path / "bad.tex")
    (tmp_path / "bad2.tex").write_text(tex_doc("see " + BS + "ref{nolabel}"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="undefined"):
        ma.compile_paper(tmp_path / "bad2.tex")


# ------------------------------------------------------- E2/E3 and mechanism macros (from the numbers JSON files)
def _e2e3_numbers():
    return {"indep_testable": 5, "indep_held": 5, "indep_untestable": 3, "var_n": 2, "var_held": 0, "secvar_comparisons": 6,
            "secvar_excluding_zero": 1, "secvar_expected_by_chance": 0.3, "secvar_p_at_least_one": 0.2649, "reset_neg_min": -0.392,
            "reset_neg_max": -0.065, "reset_pos_min": 0.0636, "reset_pos_max": 0.1469, "reset_grow_series": 8, "mode_testable": 3,
            "mode_held": 3, "mode_untestable": 3, "meas_B_min": -0.7501, "meas_B_max": -0.6907, "all_B_min": -0.7907,
            "all_B_max": -0.7020, "meas_ler_fraction_min": 0.5405, "meas_ler_fraction_max": 0.6647,
            "steane_absB_min": 0.0062, "steane_absB_max": 0.0531}


def test_e2e3_macros_format_the_numbers(tmp_path):
    import json
    p = tmp_path / "n.json"
    p.write_text(json.dumps(_e2e3_numbers()), encoding="utf-8")
    o = ma.e2e3_macros(p)
    assert o["EtwoNIndepTestable"] == "5" and o["EtwoSecK"] == "1" and o["EtwoSecN"] == "6" and o["EtwoSecExpected"] == "0.3"
    assert o["EtwoSecPAny"] == "26" and o["EtwoResetNegMin"] == "$-0.392$" and o["EtwoResetPlusMax"] == "$+0.147$"
    assert o["EthreeMeasBMin"] == "$-0.750$" and o["EthreeAllBMax"] == "$-0.702$"
    assert o["EthreeLerFracMin"] == "54" and o["EthreeLerFracMax"] == "66" and o["EtwoResetGrowN"] == "8"
    assert all(k.isalpha() for k in o)                                       # LaTeX command names: letters only


def test_mechanism_macros_format_the_numbers(tmp_path):
    import json
    n = {"n_settings": 4, "n_runs": 8}
    for lam, base, diff, bp, bm in (("0.004", 0.342, [0.0604, -0.0179, 0.1396], [0.0684, 0.0127, 0.1258], [0.008, -0.0464, 0.0626]),
                                    ("0.008", 0.355, [0.0512, -0.0204, 0.1185], [0.0439, -0.0052, 0.0928], [-0.0073, -0.0554, 0.045])):
        n[f"baseline_diff_{lam}"], n[f"diff_{lam}"], n[f"B_plus_{lam}"], n[f"B_minus_{lam}"] = base, diff, bp, bm
    p = tmp_path / "m.json"
    p.write_text(json.dumps(n), encoding="utf-8")
    o = ma.mechanism_macros(p)
    assert o["EmechNRuns"] == "8" and o["EmechBaseDiffLamFour"] == "$+0.342$" and o["EmechDiffLamFourLo"] == "$-0.018$"
    assert o["EmechBPlusLamFourHi"] == "$+0.126$" and o["EmechBMinusLamEightEst"] == "$-0.007$" and o["EmechDiffLamEightHi"] == "$+0.118$"
    assert all(k.isalpha() for k in o)


def test_real_numbers_files_agree_with_the_reports():
    import json
    e23, mech = ROOT / "results" / "processed" / "E2E3_numbers.json", ROOT / "results" / "processed" / "mechanism_numbers.json"
    rep = ROOT / "results" / "processed" / "E2E3_report.md"
    if not (e23.exists() and mech.exists() and rep.exists()):
        pytest.skip("E2/E3 numbers not present")
    n = json.loads(e23.read_text())
    text = rep.read_text(encoding="utf-8")
    assert f"{n['meas_B_min']:+.3f}" in text and f"{n['all_B_min']:+.3f}" in text and f"{n['reset_neg_min']:+.3f}" in text
    assert text.count("**yes**") >= n["indep_held"] and n["indep_held"] <= n["indep_testable"]
    m = json.loads(mech.read_text())
    mtext = (ROOT / "results" / "processed" / "mechanism_check_report.md").read_text(encoding="utf-8")
    assert f"{m['diff_0.004'][0]:+.3f}" in mtext and f"{m['B_plus_0.004'][0]:+.3f}" in mtext


# --------------------------------------------- versions, mutation counts, zero-failure list, diagnostics-based macros
def test_version_macros_equal_the_pinned_requirements():
    o = ma.version_macros()
    pins = dict(line.strip().split("==") for line in (ROOT / "requirements.txt").read_text().splitlines()
                if "==" in line and not line.startswith("#"))
    assert o["VerAer"] == pins["qiskit-aer"] and o["VerStim"] == pins["stim"] and o["VerPyMatching"] == pins["pymatching"]
    assert o["VerQiskit"] == pins["qiskit"] and o["VerPython"].startswith("3.11")


def test_mutation_macros_count_and_refuse_missed_faults(tmp_path):
    import json
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"scheduler_builders": {"total": 7, "caught": 7, "missed_or_skipped": 0},
                             "decoders": {"total": 5, "caught": 5, "missed_or_skipped": 0}}), encoding="utf-8")
    o = ma.mutation_macros(p)
    assert o == {"EmutN": "12", "EmutNScheduler": "7", "EmutNDecoders": "5"}
    p.write_text(json.dumps({"scheduler_builders": {"total": 7, "caught": 6, "missed_or_skipped": 1},
                             "decoders": {"total": 5, "caught": 5, "missed_or_skipped": 0}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missed or skipped"):
        ma.mutation_macros(p)


def test_real_mutation_summary_is_complete():
    f = ROOT / "results" / "processed" / "mutation_summary.json"
    if not f.exists():
        pytest.skip("run scripts/mutation_check.py and mutation_check_decoders.py first")
    assert ma.mutation_macros(f)["EmutN"] == "12"


def test_real_zero_list_and_diagnostic_macros_match_independent_calculation():
    import pandas as pd
    e1f, dgf = ROOT / "results" / "processed" / "E1_summary.csv", ROOT / "results" / "processed" / "diagnostics.csv"
    if not (e1f.exists() and dgf.exists()):
        pytest.skip("E1 summary or diagnostics not present")
    o = ma.e1_zero_and_diagnostic_macros(e1f, dgf)
    base = ma.e1_macros(e1f)
    assert int(o["EoneZeroOtherExactOnly"]) + int(o["EoneZeroOtherPtaOnly"]) + int(o["EoneZeroOtherBoth"]) == int(base["EoneNZeroOther"])
    assert o["EoneZeroOtherList"].count("(under") == int(base["EoneNZeroOther"])
    df = pd.read_csv(e1f, dtype={"state": str})
    d = df[(df.kind == "D") & (df.zero == 0) & (df.low_count == 0) & df.estimate.notna()]
    assert o["EoneDHeadN"] == str(len(d)) and o["EoneDNegN"] == str(int((d.estimate < 0).sum()))
    assert o["EoneDNegExclN"] == "1"
    dg = pd.read_csv(dgf, dtype={"state": str})
    flagged = dg[(dg.set == "exact") & (dg.D_neg_excl0 == 1)]
    assert len(flagged) == 1 and abs(float(flagged.iloc[0].D) - float(o["EdiagFlagEst"].strip("$"))) < 6e-4   # same config as the diagnostics
    assert o["EdiagFallbackDSevenMax"] == f"{100 * dg[(dg.set == 'exact') & (dg.code == 'bitflip_rep_d7')].fallback_pta_table.max():.1f}"


# ------------------------------------------------------- running-text wording of the count macros
def test_number_words_below_ten_only():
    assert [ma.number_word(i) for i in (0, 1, 6, 9, 10, 18)] == ["zero", "one", "six", "nine", "10", "18"]


def test_text_macros_all_neither_and_one_of():
    m = {"EzeroNPass": "6", "EzeroNConfigs": "6", "EoneNZeroBitflipExactNone": "18", "EoneNZeroBitflipZero": "18",
         "EtwoNIndepHeld": "5", "EtwoNIndepTestable": "5", "EtwoVarHeld": "0", "EtwoVarN": "2", "EtwoSecK": "1", "EtwoSecN": "6",
         "EthreeNHeld": "3", "EthreeNTestable": "3", "EoneDNegN": "2", "EmechNRuns": "8", "EoneNPairsLowCount": "12"}
    t = ma.text_macros(m)
    assert t["EzeroMetPhrase"] == "All six configurations" and t["EoneBitflipZeroPhrase"] == "all 18 configurations"
    assert t["EtwoIndepHeldPhrase"] == "all five testable series" and t["EtwoVarHeldPhrase"] == "neither noise strength"
    assert t["EtwoSecMetPhrase"] == "one of six comparisons" and t["EthreeHeldPhrase"] == "all three testable noise strengths"
    assert t["EoneDNegNW"] == "two" and t["EmechNRunsW"] == "eight"
    assert "EoneNPairsLowCountW" in t and t["EoneNPairsLowCountW"] == "12"          # not below ten: stays digits


def test_text_macros_partial_counts_and_missing_inputs():
    t = ma.text_macros({"EzeroNPass": "5", "EzeroNConfigs": "6", "EtwoVarHeld": "1", "EtwoVarN": "2", "EtwoNIndepHeld": "4", "EtwoNIndepTestable": "5"})
    assert t["EzeroMetPhrase"] == "Five of the six configurations" and t["EtwoVarHeldPhrase"] == "one of the two noise strengths"
    assert t["EtwoIndepHeldPhrase"] == "four of the five testable series"
    assert "EtwoSecMetPhrase" not in t and "EthreeHeldPhrase" not in t           # inputs absent: nothing invented
    assert ma.text_macros({"EtwoVarHeld": "2", "EtwoVarN": "2"})["EtwoVarHeldPhrase"] == "both noise strengths"
    assert ma.text_macros({"EtwoVarHeld": "0", "EtwoVarN": "3"})["EtwoVarHeldPhrase"] == "none of the three noise strengths"


def test_text_macros_phaseflip_interval_phrases():
    t = ma.text_macros({"EonePhaseflipPlusNIncl": "0", "EonePhaseflipPlusN": "8", "EonePhaseflipMinusNIncl": "2", "EonePhaseflipMinusN": "10"})
    assert t["EonePhaseflipPlusInclPhrase"] == "none of the eight configurations"
    assert t["EonePhaseflipMinusInclPhrase"] == "two of the 10 configurations"

