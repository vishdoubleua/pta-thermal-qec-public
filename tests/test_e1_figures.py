"""E1 figures and E1 macros on a small synthetic E1_summary.csv (same long format as scripts/e1_report.py writes)."""
import csv
import importlib.util
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fg = load("analysis/e1_figures.py", "e1_figures")
ma = load("scripts/make_all.py", "make_all")
e1 = load("scripts/e1_report.py", "e1_report")

HEADER = ["code", "state", "lam", "kind", "set", "decoder", "failures", "shots", "estimate", "ci_lo", "ci_hi", "low_count",
          "zero", "b_naive"]


def synthetic_rows():
    """bitflip d5: |0> all zero (exact channel noise-free), |1> computable at 3 lambdas (one low_count); steane |+> too."""
    rows = []
    n = 500000

    def rate_rows(code, state, lam, kf, zero, low):
        for ch, scale in (("exact", 1.0), ("pta", 1.3)):
            for dec, s2 in (("pta_table", 1.0), ("exact_table", 0.9), ("reference", 1.5)):
                k = int(kf * scale * s2)
                p = k / n
                rows.append([code, state, lam, "rate", ch, dec, k, n, p, p * 0.9, p * 1.1 + (1e-6 if k == 0 else 0),
                             int(low), int(zero), ""])

    def eff_rows(code, state, lam, b, d, low, zero):
        bn = e1.b_naive(code, state)
        rows.append([code, state, lam, "B", "", "", "", "", "" if zero else b, "" if zero else b - 0.05, "" if zero else b + 0.05,
                     int(low), int(zero), "" if bn is None else bn])
        rows.append([code, state, lam, "D", "", "", "", "", "" if zero else d, "" if zero else d - 0.02, "" if zero else d + 0.02,
                     int(low), int(zero), ""])

    for lam in (1e-3, 2e-3, 4e-3):
        rate_rows("bitflip_rep_d5", "0", lam, 0, True, True)
        eff_rows("bitflip_rep_d5", "0", lam, 0, 0, True, True)
    for lam, kf, b, d, low in ((1e-3, 20, -0.6, 0.05, True), (2e-3, 400, -0.8, 0.1, False), (4e-3, 900, -0.7, 0.12, False)):
        rate_rows("bitflip_rep_d5", "1", lam, kf, False, low)
        eff_rows("bitflip_rep_d5", "1", lam, b, d, low, False)
    for lam, kf, b, d in ((1e-3, 400, 0.02, 0.01), (2e-3, 700, 0.03, 0.02)):
        rate_rows("steane", "+", lam, kf, False, False)
        eff_rows("steane", "+", lam, b, d, False, False)
    return rows


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("figs") / "E1_summary.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(synthetic_rows())
    return p


def pdf_page_size_pt(path):
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", Path(path).read_bytes())
    return float(m.group(1)), float(m.group(2))


def all_font_sizes(fig):
    return [t.get_fontsize() for t in fig.findobj(lambda a: hasattr(a, "get_fontsize") and getattr(a, "get_text", lambda: "")() != "")]


def test_b_naive_agrees_between_report_and_figures():
    for code in ("bitflip_rep_d3", "bitflip_rep_d5", "bitflip_rep_d7"):
        assert fg.b_naive(code, "1") == pytest.approx(e1.b_naive(code, "1")) and fg.b_naive(code, "0") is None
    assert fg.b_naive("steane", "1") is None and fg.b_naive("bitflip_rep_d5", "1") == pytest.approx(-math.log10(2) * 3)


def test_figures_are_single_column_vector_pdfs_with_readable_fonts(csv_path, tmp_path):
    paths = fg.make_e1_figures(csv_path, tmp_path)
    names = {p.name for p in paths}
    assert names == {"E1_ler_bitflip_rep_d5_0.pdf", "E1_ler_bitflip_rep_d5_1.pdf", "E1_ler_steane_plus.pdf",
                     "E1_B_bitflip_rep_d5.pdf", "E1_B_steane.pdf", "E1_B_all.pdf"}
    for p in paths:
        data = p.read_bytes()
        assert data.startswith(b"%PDF") and b"/Subtype /Image" not in data      # vector: no raster image streams
        w, h = pdf_page_size_pt(p)
        if p.name == "E1_B_all.pdf":
            assert w == pytest.approx(7.16 * 72, abs=0.5) and h < 5.2 * 72      # two-column figure
        else:
            assert w == pytest.approx(3.5 * 72, abs=0.5) and h < 4.0 * 72       # IEEE single column


def test_every_text_element_is_at_least_8pt(csv_path):
    df = fg.load(csv_path)
    for fig in (fg.ler_figure(df, "bitflip_rep_d5", "1"), fg.b_figure(df, "bitflip_rep_d5"), fg.b_figure(df, "steane")):
        sizes = all_font_sizes(fig)
        assert sizes and min(sizes) >= fg.MIN_FONT_PT
        fg.plt.close(fig)


def test_ler_figure_plots_four_series_with_wilson_bars_and_zero_rates_as_upper_bounds(csv_path):
    df = fg.load(csv_path)
    fig = fg.ler_figure(df, "bitflip_rep_d5", "1")
    ax = fig.axes[0]
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels == ["PTA-trained table", "exact-trained table", "exact noise", "PTA noise"]   # colour = table, style = test set
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    lines = [c.lines[0] for c in ax.containers]                                   # data line of each errorbar series
    assert len(lines) == 4 and all(len(l.get_xdata()) == 3 for l in lines)
    d = df[(df.code == "bitflip_rep_d5") & (df.state == "1") & (df.kind == "rate") & (df.decoder == "pta_table") & (df.set == "exact")]
    got = sorted(float(y) for y in lines[0].get_ydata())
    assert got == pytest.approx(sorted(d.estimate))
    fg.plt.close(fig)
    fz = fg.ler_figure(df, "bitflip_rep_d5", "0")                                # all failure counts are zero
    zl = [l for l in fz.axes[0].lines if l.get_marker() == "v"]
    assert zl and any("upper bound" in t.get_text() for t in fz.legends[0].get_texts())
    ub = df[(df.code == "bitflip_rep_d5") & (df.state == "0") & (df.kind == "rate") & (df.decoder == "pta_table") & (df.set == "exact")]
    assert sorted(float(y) for y in zl[0].get_ydata()) == pytest.approx(sorted(ub.ci_hi))      # at the Wilson upper bound
    fg.plt.close(fz)


def test_b_figure_marks_b_naive_low_count_and_undefined_states(csv_path):
    df = fg.load(csv_path)
    fig = fg.b_figure(df, "bitflip_rep_d5")
    ax = fig.axes[0]
    hl = [l for l in ax.lines if l.get_linestyle() == ":" and len(l.get_ydata()) == 2]
    assert len(hl) == 1 and float(hl[0].get_ydata()[0]) == pytest.approx(-math.log10(2) * 3)      # B_naive for d=5
    texts = [t.get_text() for t in fig.legends[0].get_texts()]
    assert any("scaling est." in t for t in texts) and any("undefined" in t for t in texts)  # |0> has no computable B
    hollow = [c for c in ax.containers if hasattr(c, "lines") and c.lines[0] is not None and c.lines[0].get_mfc() == "white"]
    assert len(hollow) == 1                                                       # exactly the one low_count point
    fg.plt.close(fig)
    fs = fg.b_figure(df, "steane")
    assert not any("scaling" in t.get_text() for t in fs.legends[0].get_texts())    # no B_naive outside bit-flip |1>
    fg.plt.close(fs)


# ---------------------------------------------------------------------------------------------- macros
def test_e1_macros_use_only_headline_configs_and_report_extremes(csv_path):
    m = ma.e1_macros(csv_path)
    assert m["EoneNPairs"] == "8" and m["EoneNPairsZero"] == "3"                 # 3 zero-rate pairs of 8
    assert m["EoneNPairsHeadline"] == "4"                                         # bitflip |1> low_count one excluded
    assert m["EoneNBitflipDFive"] == "2" and m["EoneNSteane"] == "2" and m["EoneNBitflipDThree"] == "0"
    assert m["EoneBMinBitflipDFive"] == "$-0.800$" and m["EoneBMaxBitflipDFive"] == "$-0.700$"     # -0.6 (low_count) excluded
    assert "EoneBMinBitflipDThree" not in m                                        # no headline config: no macro invented
    assert m["EoneBLargestEst"] == "$-0.800$" and m["EoneBLargestLo"] == "$-0.850$" and m["EoneBLargestHi"] == "$-0.750$"
    assert m["EoneBLargestCode"] == "BitflipDFive" and m["EoneBLargestLam"] == "0.002"
    assert m["EoneBLargestState"] == "$|1_L\\rangle$" and m["EoneDLargestEst"] == "$+0.120$"


def test_e1_macros_render_valid_unique_latex_names(csv_path):
    m = {**ma.e1_macros(csv_path), "EzeroThreshold": "0.1"}
    text = ma.render_macros(m)
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", text)
    assert sorted(names) == sorted(m) and len(set(names)) == len(names)


def test_real_e1_macros_match_the_summary_csv():
    csv_file = ROOT / "results" / "processed" / "E1_summary.csv"
    if not csv_file.exists():
        pytest.skip("E1 summary not present")
    import pandas as pd
    df = pd.read_csv(csv_file, dtype={"state": str})
    m = ma.e1_macros(csv_file)
    b = df[(df.kind == "B") & (df.zero == 0) & (df.low_count == 0) & df.estimate.notna()]
    assert int(m["EoneNPairsHeadline"]) == len(b) and len(b) > 0
    big = b.loc[b.estimate.abs().idxmax()]
    assert m["EoneBLargestEst"] == f"${big.estimate:+.3f}$"


def test_open_ended_ci_is_drawn_to_the_axis_edge_and_named_in_the_legend(csv_path):
    df = fg.load(csv_path)
    m = (df.code == "bitflip_rep_d5") & (df.state == "1") & (df.kind == "B") & (df.lam == 2e-3)
    df.loc[m, "ci_lo"] = float("-inf")
    fig = fg.b_figure(df, "bitflip_rep_d5")
    ax = fig.axes[0]
    assert any("open-ended" in t.get_text() for t in fig.legends[0].get_texts())
    lo_edge = ax.get_ylim()[0]
    assert any(l.get_marker() == "v" and len(l.get_ydata()) == 1 and float(l.get_ydata()[0]) == pytest.approx(lo_edge)
               for l in ax.lines)                                                  # arrow at the lower axis edge
    assert np.isfinite(lo_edge) and all(np.isfinite(np.asarray(l.get_ydata(), float)).all() for l in ax.lines)
    fg.plt.close(fig)


def test_b_all_figure_is_a_two_column_vector_figure_with_one_panel_per_code(csv_path, tmp_path):
    df = fg.load(csv_path)
    fig = fg.b_all_figure(df)
    shown = [ax for ax in fig.axes if ax.get_visible()]
    assert len(shown) == 2                                                        # synthetic table: bit-flip d5 and Steane
    assert [ax.get_title() for ax in shown] == ["bit-flip, d=5", "Steane [[7,1,3]]"]
    assert min(all_font_sizes(fig)) >= fg.MIN_FONT_PT and fig.get_size_inches()[0] == pytest.approx(7.16)
    texts = [t.get_text() for t in shown[0].get_legend().get_texts()]
    assert any("undefined" in t for t in texts) and "$B_{\mathrm{naive}}$" in texts            # compact labels
    p = fg.save(fig, tmp_path / "all.pdf")
    w, _ = pdf_page_size_pt(p)
    assert w == pytest.approx(7.16 * 72, abs=0.5) and b"/Subtype /Image" not in p.read_bytes()
