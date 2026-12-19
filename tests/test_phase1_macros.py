"""Phase 1 revision macros (scripts/phase1_macros.py): valid names, no clash with the existing macros, values traceable
to the result files."""
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "results" / "processed"
pytestmark = pytest.mark.skipif(not (PROC / "stage5_summary.json").exists(), reason="Phase 1 results not present")


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("phase1_macros", ROOT / "scripts" / "phase1_macros.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def macros(mod):
    return mod.phase1_macros()


def test_names_are_letters_only_and_new(macros):
    assert all(re.fullmatch(r"[A-Za-z]+", k) for k in macros)
    gen = ROOT / "results" / "generated" / "results_macros.tex"
    old = gen.read_text(encoding="utf-8") if gen.exists() else ""                    # absent in the public release
    existing = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", old))
    clash = {k for k in macros if k in existing and not k.startswith(("Stwo", "Sthree", "Esix", "Eseven", "Eeight", "Sfive", "Sone", "Abs", "PredDate"))}
    assert not clash


def test_values_trace_to_result_files(macros):
    s2 = json.loads((PROC / "stage2_summary.json").read_text())["P1"]["slopes"]
    assert macros["StwoSlopeExactDSeven"] == f"{s2['exact_map_exact_noise|d7']['slope']:.2f}"
    s5 = json.loads((PROC / "stage5_summary.json").read_text())["parity_pta"]
    assert (macros["SfivePEightYes"], macros["SfivePEightN"]) == (str(s5["P8"]["n_yes"]), str(s5["P8"]["n_testable"]))
    b = float(macros["SthreeSteaneAbsBMax"])
    assert abs(float(macros["SthreeSteaneAbsBMaxPct"]) - 100 * (10 ** b - 1)) < 0.2
    assert int(macros["EsixParityNegOne"]) == int(macros["EsixParityNOne"])                 # sign claim as computed


def test_signed_values_are_math_mode(macros):
    for k, v in macros.items():
        if v.startswith("$") and ("+" in v or "-" in v) and "times" not in v and "^" not in v:
            assert re.fullmatch(r"\$[+-]\d+\.\d+\$", v), (k, v)
