"""Interpretation notes (src/notes.py) and the B vs B_naive comparison of the E1 report."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import notes

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


e1 = load("e1_report")


def test_fallback_caution_reports_the_computed_maximum_for_d7():
    rows = [("bitflip_rep_d7", "1", 2e-3, 0.0132), ("bitflip_rep_d7", "0", 8e-3, 0.1281), ("bitflip_rep_d5", "1", 8e-3, 0.30)]
    text = " ".join(notes.fallback_caution(rows))
    assert "12.8%" in text and "bitflip_rep_d7" in text and "0.008" in text and "table with matching" in text
    assert "30.0%" not in text                                                  # other codes do not leak in
    assert notes.fallback_caution([("bitflip_rep_d7", "1", 1e-3, 0.01)]) == []     # small fallback: no warning
    assert notes.fallback_caution([("steane", "0", 1e-3, 0.9)]) == []              # code absent


def test_chance_note_counts_and_judges():
    t = notes.chance_note(1, 54)
    assert t.startswith("1 of 54") and "1.4 would be expected" in t and "within chance" in t
    assert "MORE than chance" in notes.chance_note(9, 54)
    assert "No computable" in notes.chance_note(0, 0)


def fake(code, lam, est, ci, low=False, zero=False):
    b = SimpleNamespace(estimate=est, ci=ci, paired=False, low_count=low, open_ended=False, flag=None)
    return {"config": SimpleNamespace(code=code, state="1", lam=lam), "B": b, "low_count": low, "zero": zero}


def test_naive_comparison_uses_only_lambdas_where_all_three_distances_are_headline():
    done = []
    for lam, ests in ((1e-3, (-0.5, -0.8, -0.7)), (4e-3, (-0.49, -0.76, -1.05)), (8e-3, (-0.45, -0.70, -0.88))):
        for code, e in zip(("bitflip_rep_d3", "bitflip_rep_d5", "bitflip_rep_d7"), ests):
            done.append(fake(code, lam, e, (e - 0.05, e + 0.05), low=(lam == 1e-3 and code == "bitflip_rep_d7")))
    done.append(fake("bitflip_rep_d5", 2e-3, -0.8, (-0.9, -0.7)))                  # d5 alone: no complete triple at 2e-3
    sec = "\n".join(e1.naive_comparison_section(done))
    assert "| 0.004 | 3 | -0.490 |" in sec and "| 0.008 | 7 |" in sec
    assert "| 0.001 |" not in sec and "| 0.002 |" not in sec                         # incomplete / low_count lambdas excluded
    assert sec.count("| 0.004 |") == 3 and sec.count("| 0.008 |") == 3              # one row per distance, no averaging
    bn7 = -math.log10(2) * 4
    assert f"| 0.004 | 7 | -1.050 | [-1.100, -1.000] | {bn7:+.3f} | {-1.05 - bn7:+.3f} |" in sec
    assert "scaling estimate, not a fit" in sec


def test_naive_comparison_with_no_complete_lambda_says_so():
    sec = "\n".join(e1.naive_comparison_section([fake("bitflip_rep_d3", 1e-3, -0.5, (-0.6, -0.4))]))
    assert "No λ has all three distances" in sec


def test_diagnostic_fallbacks_reads_exact_test_set_rows(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("code,state,lam,set,fallback_pta_table\nbitflip_rep_d7,1,0.002,exact,0.013\nbitflip_rep_d7,1,0.002,pta,0.5\n",
                 encoding="utf-8")
    assert e1.diagnostic_fallbacks(p) == [("bitflip_rep_d7", "1", 0.002, 0.013)]
    assert e1.diagnostic_fallbacks(tmp_path / "missing.csv") == []
