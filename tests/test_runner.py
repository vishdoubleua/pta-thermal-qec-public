"""Step 9 tests: stopping rule, training sets, resumability, runs.csv."""
import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src import campaign as C, config, runner as R, simulator as M
from src.decoders import failures, features

ROOT = Path(__file__).resolve().parent.parent
CFG = C.CampaignConfig("bitflip_rep_d3", "1", 8e-3, "exact", 1.0, "all_ops")          # noisy: many failures
CFG_PTA = replace(CFG, channel="pta")
CFG_ZERO = C.CampaignConfig("bitflip_rep_d3", "0", 8e-3, "exact", 1.0, "all_ops")      # exactly noise-free


def settings(tmp_path, **kw):
    base = dict(batch_size=1000, shot_cap=6000, training_shots=3000, failure_target=40, rounds=3,
                out_dir=tmp_path, runs_csv=tmp_path / "runs.csv")
    base.update(kw)
    return R.Settings(**base)


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ settings and stopping rule
def test_settings_from_common_use_the_applied_tier_b():
    s = R.Settings.from_common()
    assert (s.batch_size, s.shot_cap, s.training_shots, s.failure_target) == (10_000, 500_000, 500_000, 400)
    assert s.runs_csv == Path(M.RAW_DIR) / "runs.csv"
    with pytest.raises(ValueError):
        R.Settings(batch_size=1000, shot_cap=2500, training_shots=3000, failure_target=10, rounds=3)   # not whole batches
    with pytest.raises(ValueError):
        R.Settings(batch_size=1000, shot_cap=0, training_shots=3000, failure_target=10, rounds=3)


def test_should_stop_rule():
    assert R.should_stop(399, 499_999, 400, 500_000) is None
    assert R.should_stop(400, 10_000, 400, 500_000) == "failures"
    assert R.should_stop(450, 500_000, 400, 500_000) == "failures"        # both: the failure target is reported
    assert R.should_stop(0, 500_000, 400, 500_000) == "cap"
    assert R.should_stop(399, 500_000, 400, 500_000) == "cap"


# ------------------------------------------------------------------------------ one config
def test_stops_at_the_first_batch_boundary_with_enough_failures(tmp_path):
    s = settings(tmp_path, failure_target=300)
    cache = R.GroupCache()
    row = R.run_config(CFG, s, cache, experiment="E1")
    assert row["status"] == "done" and row["stop_reason"] == "failures"
    n = row["n_batches"]
    assert row["shots"] == n * 1000 and 1 < n < 6 and row["failures_pta_table"] >= 300
    rc = R.make_run_config(CFG, s)
    cc, _ = M.prepare(rc)
    dec = cache.group.decoders["pta_table"]
    cum = 0
    for b in range(n - 1):                                  # one batch earlier the target had NOT been reached
        batch = M.load_batch(M.batch_path(tmp_path, rc, b))
        f = features(cc, batch.bits, "relevant", "test")
        cum += int(failures(f, dec.predict(f)[0]).sum())
    assert cum < 300 <= row["failures_pta_table"]


def test_runs_to_the_cap_when_there_are_no_failures(tmp_path):
    row = R.run_config(CFG_ZERO, settings(tmp_path), experiment="E1")
    assert row["stop_reason"] == "cap" and row["shots"] == 6000 == row["shot_cap"]
    assert row["failures_pta_table"] == row["failures_exact_table"] == row["failures_matching"] == 0


def test_row_contents_and_runs_csv(tmp_path):
    s = settings(tmp_path)
    row = R.run_config(CFG, s, experiment="E1")
    (r,) = rows(s.runs_csv)
    assert list(r) == R.COLUMNS                                  # header = schema
    rc = R.make_run_config(CFG, s)
    assert r["config_hash"] == rc.hash and r["experiment"] == "E1" and r["code"] == "bitflip_rep_d3"
    assert int(r["seed0"]) == M.batch_seed(rc.hash, 0)
    assert r["git_commit"] and r["git_dirty"] in ("0", "1")
    assert int(r["shots"]) == row["shots"] and float(r["shots_per_s"]) > 0 and float(r["sim_wall_s"]) > 0
    assert r["failures_matching"] != "" and r["failures_textbook"] == ""      # repetition code: matching reference
    assert int(r["failures_pta_table"]) >= s.failure_target
    assert 0 <= float(r["fallback_pta_table"]) <= 1 and 0 <= float(r["fallback_exact_table"]) <= 1
    assert r["failures_pta_table_all"] == ""                                 # supplementary not requested
    assert r["train_hash_pta"] != r["train_hash_exact"] != r["config_hash"] and r["train_hash_pta"] != r["config_hash"]
    assert int(r["train_shots"]) == 3000


def test_training_sets_for_both_channels_with_role_train_and_disjoint_seeds(tmp_path):
    s = settings(tmp_path)
    row = R.run_config(CFG, s)
    for ch in ("pta", "exact"):
        rc_tr = M.RunConfig("bitflip_rep_d3", "1", 8e-3, ch, role="train")
        assert row[f"train_hash_{ch}"] == rc_tr.hash
        files = [M.batch_path(tmp_path, rc_tr, b) for b in range(3)]
        assert all(f.exists() for f in files) and not M.batch_path(tmp_path, rc_tr, 3).exists()
        assert M.load_batch(files[0]).rc.role == "train"
    rc_te = R.make_run_config(CFG, s)
    seeds_tr = {M.batch_seed(row[f"train_hash_{ch}"], b) for ch in ("pta", "exact") for b in range(3)}
    seeds_te = {M.batch_seed(rc_te.hash, b) for b in range(row["n_batches"])}
    assert not seeds_tr & seeds_te
    assert not any(M.batch_path(tmp_path, rc_te, b).exists() is False for b in range(row["n_batches"]))


def test_steane_row_has_textbook_reference_and_optional_supplementary(tmp_path):
    c = C.CampaignConfig("steane", "0", 1e-3, "exact", 1.0, "all_ops")
    s = settings(tmp_path, shot_cap=2000, training_shots=2000, failure_target=10_000, supplementary_max_lam=2e-3)
    row = R.run_config(c, s, experiment="E1")
    assert row["failures_textbook"] != "" and row["failures_matching"] == ""
    assert row["failures_pta_table_all"] != "" and row["failures_exact_table_all"] != ""
    assert 0 <= float(row["fallback_pta_table_all"]) <= 1 and 0 <= float(row["fallback_exact_table_all"]) <= 1
    # all-stabiliser tables are only for lambda <= 2e-3
    c2 = replace(c, lam=4e-3)
    s2 = settings(tmp_path / "b", shot_cap=2000, training_shots=2000, failure_target=10_000, supplementary_max_lam=2e-3)
    row2 = R.run_config(c2, s2)
    assert row2.get("failures_pta_table_all", "") == ""


# ------------------------------------------------------------------------ resumability
def _count_runs(monkeypatch):
    calls = []
    orig = M.run_batch
    monkeypatch.setattr(M, "run_batch", lambda *a, **k: calls.append(a[1]) or orig(*a, **k))
    return calls


def test_completed_config_is_skipped_without_simulation_and_without_duplicate_rows(tmp_path, monkeypatch):
    s = settings(tmp_path)
    first = R.run_config(CFG, s, experiment="E1")
    calls = _count_runs(monkeypatch)
    again = R.run_config(CFG, s, experiment="E1")
    assert again["status"] == "skipped" and not calls
    assert again["failures_pta_table"] == first["failures_pta_table"]
    assert len(rows(s.runs_csv)) == 1


def test_missing_csv_row_is_repaired_from_the_marker(tmp_path, monkeypatch):
    s = settings(tmp_path)
    R.run_config(CFG, s)
    s.runs_csv.unlink()                                          # crash between marker and csv write
    calls = _count_runs(monkeypatch)
    out = R.run_config(CFG, s)
    assert out["status"] == "skipped" and not calls and len(rows(s.runs_csv)) == 1


def test_crash_mid_config_resumes_and_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    s = settings(tmp_path / "crash", failure_target=10_000)                # never stops early: runs to the cap
    clean = R.run_config(CFG, settings(tmp_path / "clean", failure_target=10_000))
    orig = M.run_batch
    state = {"n": 0}

    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] == 9:                                           # 6 training batches + test batches 0, 1 fine
            raise RuntimeError("simulated crash")
        return orig(*a, **k)

    monkeypatch.setattr(M, "run_batch", flaky)
    with pytest.raises(RuntimeError):
        R.run_config(CFG, s)
    rc = R.make_run_config(CFG, s)
    assert not R.done_path(s, rc).exists() and not s.runs_csv.exists()
    assert M.batch_path(s.out_dir, rc, 1).exists() and not M.batch_path(s.out_dir, rc, 2).exists()
    monkeypatch.setattr(M, "run_batch", orig)
    calls = _count_runs(monkeypatch)
    resumed = R.run_config(CFG, s)
    assert calls == [2, 3, 4, 5]                                      # only the missing test batches; training reused
    for k in ("shots", "n_batches", "stop_reason", "failures_pta_table", "failures_exact_table", "failures_matching",
              "fallback_pta_table", "fallback_exact_table", "seed0", "config_hash", "train_hash_pta", "train_hash_exact"):
        assert resumed[k] == clean[k], k
    assert len(rows(s.runs_csv)) == 1


def test_changed_settings_do_not_silently_reuse_a_completed_config(tmp_path):
    R.run_config(CFG, settings(tmp_path))
    with pytest.raises(RuntimeError, match="different settings"):
        R.run_config(CFG, settings(tmp_path, shot_cap=9000))


def test_group_members_share_training_sets(tmp_path, monkeypatch):
    s = settings(tmp_path)
    cache = R.GroupCache()
    R.run_config(CFG, s, cache)
    calls = _count_runs(monkeypatch)
    row2 = R.run_config(CFG_PTA, s, cache)                            # same group: no training batch is simulated
    assert calls == list(range(row2["n_batches"]))                    # test batches 0..n-1 of the PTA config only
    rc_tr = M.RunConfig("bitflip_rep_d3", "1", 8e-3, "pta", role="train")
    assert len(list(Path(tmp_path).glob(f"{rc_tr.hash}_b*.npz"))) == 3
    assert cache.key == R.group_key(CFG_PTA) and len(rows(s.runs_csv)) == 2


def test_runner_checks_seed_disjointness_before_writing_anything(tmp_path, monkeypatch):
    seen = {}
    orig = R.assert_no_overlap

    def spy(train, test):
        seen["train_roles"] = {f.role for f in train}
        seen["test_roles"] = {f.role for f in test}
        seen["n_train_intervals"] = sum(len(f.intervals) for f in train)
        seen["test_intervals"] = [iv for f in test for iv in f.intervals]
        orig(train, test)

    monkeypatch.setattr(R, "assert_no_overlap", spy)
    s = settings(tmp_path)
    row = R.run_config(CFG, s)
    assert seen["train_roles"] == {"train"} and seen["test_roles"] == {"test"}
    assert seen["n_train_intervals"] == 6 and len(seen["test_intervals"]) == row["n_batches"]

    def boom(train, test):
        raise AssertionError("overlap")

    monkeypatch.setattr(R, "assert_no_overlap", boom)
    s2 = settings(tmp_path / "x")
    with pytest.raises(AssertionError):
        R.run_config(CFG, s2)
    assert not R.done_path(s2, R.make_run_config(CFG, s2)).exists() and not s2.runs_csv.exists()


def test_deterministic_across_output_directories(tmp_path):
    a = R.run_config(CFG, settings(tmp_path / "a"))
    b = R.run_config(CFG, settings(tmp_path / "b"))
    for k in ("shots", "failures_pta_table", "failures_exact_table", "failures_matching", "fallback_pta_table"):
        assert a[k] == b[k], k


# ------------------------------------------------------------------ enumeration and CLI
def test_enumeration_is_e1_first_deduplicated_and_group_contiguous():
    items = C.enumerate_by_experiment()
    assert len(items) == len({c for _, c in items}) == 296
    exps = [e for e, _ in items]
    assert exps == sorted(exps) and exps.count("E1") == 156 and exps.count("E2") == 80 and exps.count("E3") == 60
    seen, last = set(), None
    for _, c in items:                                               # every decoder group is one contiguous run
        k = R.group_key(c)
        if k != last:
            assert k not in seen, k
            seen.add(k)
            last = k
    assert len(seen) == len(C.groups([c for _, c in items])) == 138


def test_select_filters():
    items = C.enumerate_by_experiment()
    sel = R.select(items, experiments=["E1"], code="steane", channel="exact")
    assert len(sel) == 18 and all(c.code == "steane" and c.channel == "exact" for _, c in sel)
    assert len(R.select(items, lam=1e-3, noise_mode="meas_only")) == 10


def test_hours_with_group_training_arithmetic():
    cs = [C.CampaignConfig("steane", "0", 1e-3, "exact"), C.CampaignConfig("steane", "0", 1e-3, "pta")]
    rates = {("steane", "exact_mixture"): 1000.0, ("steane", "pta"): 2000.0, ("steane", "exact_kraus"): 500.0}
    # tests: 5e5/1000 + 5e5/2000 s; one group: PTA training 5e5/2000 s + exact training 5e5/1000 s
    assert C.hours_with_group_training(cs, rates, 500_000, 500_000) == pytest.approx((500 + 250 + 250 + 500) / 3600)
    kr = [C.CampaignConfig("steane", "0", 1e-3, "exact", 1.5)]
    assert C.hours_with_group_training(kr, rates, 500_000, 500_000) == pytest.approx((1000 + 250 + 1000) / 3600)


def test_applied_tier_b_still_fits_the_limit_when_both_tables_are_trained_per_group():
    pilot = json.loads((ROOT / "results" / "raw" / "pilot.json").read_text())
    rates = {tuple(k.split("|")): v for k, v in pilot["rates_per_code_shots_per_s"].items()}
    camp = C.enumerate_campaign()
    common = config.load_common()
    h = C.hours_with_group_training(camp, rates, common["shot_cap"], common["training_shots"])
    assert h <= C.LIMIT_HOURS, h                  # 58.9 h at the pilot rates: thin margin, worst case (every config at cap)
    assert h > 50


def run_cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiment.py"), *args], capture_output=True,
                          text=True, cwd=ROOT, timeout=600)


def test_cli_dry_run_and_small_real_run(tmp_path):
    r = run_cli("--dry-run", "--experiments", "E1", "--code", "steane", "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "36 configurations selected, 0 complete, 36 to do" in r.stdout and "worst-case time" in r.stdout
    args = ["--experiments", "E1", "--code", "bitflip_rep_d3", "--state", "1", "--lam", "0.008", "--channel", "exact",
            "--shot-cap", "3000", "--training-shots", "2000", "--batch-size", "1000", "--failure-target", "20",
            "--out-dir", str(tmp_path)]
    r = run_cli(*args)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "'done': 1" in r.stdout and len(rows(tmp_path / "runs.csv")) == 1
    r = run_cli(*args)                                                # rerun: nothing left to do
    assert r.returncode == 0 and "'done': 0, 'skipped': 1" in r.stdout and len(rows(tmp_path / "runs.csv")) == 1
    r = run_cli("--dry-run", *args)
    assert "1 configurations selected, 1 complete, 0 to do" in r.stdout


# ------------------------------------------------------------- per-shot bits from saved batches (Step 10)
def test_per_shot_failures_recompute_the_runs_csv_counts_from_saved_batches(tmp_path, monkeypatch):
    s = settings(tmp_path, failure_target=300)
    row = R.run_config(CFG, s, experiment="E1")
    calls = _count_runs(monkeypatch)
    bits = R.per_shot_failures(CFG, s)
    assert not calls                                                        # nothing simulated
    assert set(bits) == {"pta_table", "exact_table", "reference"}
    assert all(v.dtype == bool and v.size == row["shots"] for v in bits.values())
    assert int(bits["pta_table"].sum()) == row["failures_pta_table"]
    assert int(bits["exact_table"].sum()) == row["failures_exact_table"]
    assert int(bits["reference"].sum()) == row["failures_matching"]
    # the same shots for every decoder: the decoders disagree on some shots but agree on most
    assert 0 < (bits["pta_table"] != bits["exact_table"]).mean() < 0.5
    with pytest.raises(FileNotFoundError):
        R.per_shot_failures(CFG_ZERO, s)                                    # never run: no saved batches


def test_second_training_seed_uses_independent_batches(tmp_path):
    s = settings(tmp_path)
    g1 = R.build_group(CFG, s)
    g2 = R.build_group(CFG, s, train_role="train2")
    assert g1.train_hash["pta"] != g2.train_hash["pta"] and g1.train_hash["exact"] != g2.train_hash["exact"]
    from src.decoders import assert_disjoint
    assert_disjoint(list(g1.train.values()), list(g2.train.values()))
    assert all(f.role == "train2" for f in g2.train.values())
    assert g1.decoders["pta_table"].table.n_train == g2.decoders["pta_table"].table.n_train == 3000
    assert not (g1.train["exact"].key == g2.train["exact"].key).all()       # different shots
    assert len(list(Path(tmp_path).glob("*.npz"))) == 12                    # 2 seeds x 2 channels x 3 batches


# ----------------------------------------------------------------- low_count column, T2/T1 filter (Step 11)
def test_low_count_column_in_runs_csv(tmp_path):
    zero = R.run_config(CFG_ZERO, settings(tmp_path / "z"))                  # exact |0>: zero failures everywhere
    assert zero["low_count"] == 1 and zero["failures_exact_table"] == 0
    noisy = R.run_config(CFG, settings(tmp_path / "n"))
    assert noisy["low_count"] == 0 and min(noisy["failures_pta_table"], noisy["failures_exact_table"]) >= 30
    assert [r["low_count"] for r in rows(tmp_path / "z" / "runs.csv")] == ["1"]
    assert "low_count" in R.COLUMNS


def test_select_by_t2_over_t1_picks_exactly_the_e0_configs():
    items = C.enumerate_by_experiment()
    sel = [x for ch in ("exact", "pta") for x in R.select(items, code="steane", channel=ch, t2_over_t1=2.0,
                                                          noise_mode="all_ops")]
    assert len(sel) == 12 and {e for e, _ in sel} == {"E2"}                  # shared with E2: 3 states x 2 lambda x 2 channels
    assert {c.lam for _, c in sel} == {1e-3, 4e-3} and {c.state for _, c in sel} == {"0", "1", "+"}
    assert {c.t2_over_t1 for _, c in sel} == {2.0} and {c.noise_mode for _, c in sel} == {"all_ops"}
    assert len(R.select(items, code="steane", t2_over_t1=2.0)) == 18         # with the 6 reset configs at T2/T1 = 2.0
