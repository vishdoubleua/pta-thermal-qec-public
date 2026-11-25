"""scripts/diagnostics.py on a tiny bit-flip d3 case (|1>, one lambda, 1000-shot batches)."""
import csv
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from src import campaign as C, runner as R, simulator, stats
from src.decoders.events import features

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("diagnostics", ROOT / "scripts" / "diagnostics.py")
dg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dg)

LAM = 8e-3


def small_settings(tmp_path):
    return R.Settings(batch_size=1000, shot_cap=4000, training_shots=3000, failure_target=10_000, rounds=3,
                      out_dir=tmp_path, runs_csv=tmp_path / "runs.csv")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    s = small_settings(tmp_path_factory.mktemp("dg"))
    pairs = [p for p in dg.pairs_of(C.enumerate_by_experiment(), {"E1"})
             if p[0].code == "bitflip_rep_d3" and p[0].state == "1" and abs(p[0].lam - LAM) < 1e-12]
    assert len(pairs) == 1
    cache = R.GroupCache()
    for c in pairs[0]:
        R.run_config(c, s, cache, experiment="E1")
    return s, pairs[0]


def test_pairs_of_groups_exact_and_pta_of_the_same_setting():
    pairs = dg.pairs_of(C.enumerate_by_experiment(), {"E1"})
    assert len(pairs) == 78 and all(a.channel == "exact" and b.channel == "pta" for a, b in pairs)
    assert all((a.code, a.state, a.lam, a.t2_over_t1, a.noise_mode) == (b.code, b.state, b.lam, b.t2_over_t1, b.noise_mode)
               for a, b in pairs)
    e23 = dg.pairs_of(C.enumerate_by_experiment(), {"E2", "E3"})
    assert len(e23) > 0 and all(a.t2_over_t1 is not None for a, _ in e23)


def test_incomplete_pair_refused(tmp_path):
    ce = C.CampaignConfig("bitflip_rep_d3", "1", LAM, "exact", 1.0, "all_ops")
    with pytest.raises(RuntimeError, match="not complete"):
        dg.diagnose_pair(ce, ce, small_settings(tmp_path))


def test_disagreement_events_and_fallback_match_independent_computation(finished):
    s, (ce, cp) = finished
    r = dg.diagnose_pair(ce, cp, s, n_boot=300)
    group = R.build_group(ce, s)
    bits = {ch: R.per_shot_failures(c, s, group) for ch, c in (("exact", ce), ("pta", cp))}   # the runner's own helper
    for ch in ("exact", "pta"):
        want = float((bits[ch]["pta_table"] ^ bits[ch]["exact_table"]).mean())
        assert r["sets"][ch]["disagree"] == pytest.approx(want)
        assert r["sets"][ch]["fail"]["pta_table"] == int(bits[ch]["pta_table"].sum())
        assert all(0.0 <= v <= 1.0 for v in r["sets"][ch]["fallback"].values())
    # events: recompute the mean detection-event count straight from the saved batches
    means = {}
    for ch, c in (("exact", ce), ("pta", cp)):
        rc = R.make_run_config(c, s)
        cc, _ = simulator.prepare(rc)
        tot = n = 0
        for b in range(4):
            batch = simulator.load_batch(simulator.batch_path(s.out_dir, rc, b))
            f = features(cc, batch.bits, "relevant", "test", [(batch.seed, batch.seed + batch.shots)])
            tot += float(f.events.sum()); n += f.shots
        means[ch] = tot / n
    assert r["events_ratio"] == pytest.approx(means["exact"] / means["pta"])
    assert r["sets"]["exact"]["shots"] == r["sets"]["pta"]["shots"] == 4000
    # D agrees with the E1 report's definition (paired bootstrap on the exact test set)
    d = stats.decoder_effect(bits["exact"]["pta_table"], bits["exact"]["exact_table"], True, 300, 0)
    assert r["D"].estimate == pytest.approx(d.estimate) and r["flag"] == dg.is_negative_significant(d)
    # training diagnostics come from the training sets of the group
    assert r["train"]["shots"] == 3000 and r["train"]["flips"]["exact"] == int(group.train["exact"].y.sum())
    assert r["train"]["histories"]["pta_table"] == group.decoders["pta_table"].table.n_histories


def test_flag_logic_requires_negative_estimate_and_ci_excluding_zero():
    class D:                       # the only attributes the flag reads
        def __init__(self, estimate, ci): self.estimate, self.ci = estimate, ci
    assert dg.is_negative_significant(D(-0.1, (-0.2, -0.05)))
    assert not dg.is_negative_significant(D(-0.1, (-0.2, 0.01)))            # CI covers 0
    assert not dg.is_negative_significant(D(0.1, (0.05, 0.2)))              # positive
    assert not dg.is_negative_significant(D(None, None))                    # undefined (zero rate)
    x = np.zeros(4000, bool); x[:300] = True
    y = np.zeros(4000, bool); y[:420] = True
    assert dg.is_negative_significant(stats.decoder_effect(x, y, True, 500, 0))          # real bootstrap object


def test_csv_and_markdown_report_flagged_configs(finished, tmp_path):
    s, (ce, cp) = finished
    r = dg.diagnose_pair(ce, cp, s, n_boot=300)
    forced = dict(r, flag=True, D=stats.decoder_effect(np.r_[np.ones(300, bool), np.zeros(3700, bool)],
                                                       np.r_[np.ones(420, bool), np.zeros(3580, bool)], True, 300, 0))
    md = dg.render_md([forced], 1)
    head = md.split("## All diagnosed configs")[0]
    assert "bitflip_rep_d3" in head and "train flips PTA / exact" in head and "D<0" in md
    assert "None." in dg.render_md([dict(r, flag=False)], 1).split("## All diagnosed configs")[0]
    out = tmp_path / "d.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(dg.CSV_COLUMNS); w.writerows(dg.csv_rows([r]))
    rows = list(csv.DictReader(open(out, newline="", encoding="utf-8")))
    assert [x["set"] for x in rows] == ["exact", "pta"] and all(len(x) == len(dg.CSV_COLUMNS) for x in rows)
    assert float(rows[0]["disagree_frac"]) == pytest.approx(r["sets"]["exact"]["disagree"])


def test_runs_single_threaded_and_lowers_priority_without_error():
    import os
    assert os.environ["OMP_NUM_THREADS"] and dg.lower_priority() is None
