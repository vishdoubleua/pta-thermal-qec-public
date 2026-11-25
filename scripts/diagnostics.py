"""Per-config diagnostics of the decoder pair (low priority, single thread: it runs next to a simulation campaign).

    python scripts/diagnostics.py [--experiments E1] [--out-csv results/processed/diagnostics.csv]
                                  [--out-md results/processed/diagnostics.md]

For every complete (exact, PTA) pair, from the saved batches (nothing is simulated), on EACH test set (exact, PTA):
  * disagree: fraction of test shots where the two tables disagree on the outcome, i.e. exactly one of them fails;
  * fallback: each table's fallback fraction (unseen or tied histories sent to the fallback decoder);
  * events: mean detection events per shot, and the ratio exact / PTA (the PTA test set is the denominator).
Every config with D < 0 whose 95% CI excludes 0 (D as in scripts/e1_report.py: paired bootstrap, PTA-trained over
exact-trained table on the exact test set) is flagged, with the training-set failure counts (training shots whose
logical outcome is flipped, per channel), the number of histories in each table and the fallback fractions.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                                   # before numpy is imported

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, notes, runner, simulator, stats  # noqa: E402
from src.decoders import failures  # noqa: E402
from src.decoders.events import features  # noqa: E402

N_BOOT = 4000
CSV_COLUMNS = ["code", "state", "lam", "t2_over_t1", "noise_mode", "set", "shots", "disagree_frac", "fallback_pta_table",
               "fallback_exact_table", "events_per_shot", "events_ratio_exact_over_pta", "fail_pta_table", "fail_exact_table",
               "D", "D_lo", "D_hi", "D_neg_excl0", "train_flips_pta", "train_flips_exact", "train_shots",
               "histories_pta_table", "histories_exact_table"]


def lower_priority() -> None:
    """Below-normal scheduling priority (Windows) / nice 10 (POSIX); never raises."""
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        else:
            os.nice(10)
    except Exception:
        pass


def pairs_of(items, experiments):
    """(exact, PTA) configs sharing (code, state, lambda, T2/T1, noise mode), ordered as enumerated."""
    by = {}
    for exp, c in items:
        if exp in experiments and c.channel in ("exact", "pta"):
            by.setdefault((c.code, c.state, c.lam, c.t2_over_t1, c.noise_mode), {})[c.channel] = c
    return [(v["exact"], v["pta"]) for v in by.values() if "exact" in v and "pta" in v]


def is_negative_significant(d) -> bool:
    """D < 0 with a 95% CI that excludes 0 (point estimate defined, upper bound below 0)."""
    return d.estimate is not None and d.ci is not None and d.estimate < 0 and d.ci[1] < 0


def scan_test_set(c, settings, group):
    """One pass over the saved test batches of `c`: per-shot failure bits of both tables, fallback fractions, events."""
    rc = runner.make_run_config(c, settings)
    cc, _ = simulator.prepare(rc)
    n_batches = int(__import__("json").loads(runner.done_path(settings, rc).read_text())["n_batches"])
    names = ("pta_table", "exact_table")
    fails = {n: [] for n in names}
    fb = {n: 0.0 for n in names}
    shots = 0
    ev = 0.0
    for b in range(n_batches):
        batch = simulator.load_batch(simulator.batch_path(settings.out_dir, rc, b))
        feats = features(cc, batch.bits, "relevant", "test", [(batch.seed, batch.seed + batch.shots)])
        for n in names:
            flip, info = group.decoders[n].predict(feats)
            fails[n].append(failures(feats, flip))
            fb[n] += info["fallback_fraction"] * feats.shots
        shots += feats.shots
        ev += float(feats.events.sum())
    bits = {n: np.concatenate(v) for n, v in fails.items()}
    return {"bits": bits, "shots": shots, "fallback": {n: fb[n] / shots for n in names}, "events_per_shot": ev / shots}


def diagnose_pair(c_exact, c_pta, settings, n_boot=N_BOOT, seed=0):
    for c in (c_exact, c_pta):
        if not runner.done_path(settings, runner.make_run_config(c, settings)).exists():
            raise RuntimeError(f"{c} is not complete: run the runner first")
    group = runner.build_group(c_exact, settings)
    scans = {ch: scan_test_set(c, settings, group) for ch, c in (("exact", c_exact), ("pta", c_pta))}
    d = stats.decoder_effect(scans["exact"]["bits"]["pta_table"], scans["exact"]["bits"]["exact_table"], True, n_boot, seed)
    ratio = (scans["exact"]["events_per_shot"] / scans["pta"]["events_per_shot"]
             if scans["pta"]["events_per_shot"] > 0 else None)
    out = {"config": c_exact, "D": d, "flag": is_negative_significant(d), "events_ratio": ratio, "sets": {}}
    for ch in ("exact", "pta"):
        s = scans[ch]
        out["sets"][ch] = {"shots": s["shots"], "events_per_shot": s["events_per_shot"], "fallback": s["fallback"],
                           "fail": {n: int(s["bits"][n].sum()) for n in s["bits"]},
                           "disagree": float((s["bits"]["pta_table"] ^ s["bits"]["exact_table"]).mean())}
    out["train"] = {"flips": {ch: int(group.train[ch].y.sum()) for ch in ("pta", "exact")},
                    "shots": group.train["exact"].shots,
                    "histories": {n: group.decoders[n].table.n_histories for n in ("pta_table", "exact_table")}}
    return out


def csv_rows(results):
    for r in results:
        c, t, d = r["config"], r["train"], r["D"]
        for ch in ("exact", "pta"):
            s = r["sets"][ch]
            yield [c.code, c.state, c.lam, c.t2_over_t1, c.noise_mode, ch, s["shots"], s["disagree"],
                   s["fallback"]["pta_table"], s["fallback"]["exact_table"], s["events_per_shot"],
                   "" if r["events_ratio"] is None else r["events_ratio"], s["fail"]["pta_table"], s["fail"]["exact_table"],
                   "" if d.estimate is None else d.estimate, "" if d.ci is None else d.ci[0], "" if d.ci is None else d.ci[1],
                   int(r["flag"]), t["flips"]["pta"], t["flips"]["exact"], t["shots"], t["histories"]["pta_table"],
                   t["histories"]["exact_table"]]


def render_md(results, n_pairs):
    flagged = [r for r in results if r["flag"]]
    md = ["# Decoder-pair diagnostics", "", f"Generated {datetime.datetime.now().isoformat(timespec='seconds')}.", "",
          f"{len(results)} of {n_pairs} pairs diagnosed. Per config and test set: the fraction of shots on which the two "
          "tables disagree (exactly one fails), each table's fallback fraction, and the exact / PTA ratio of the mean "
          "detection-event count per shot (full table: diagnostics.csv).", "",
          "## Notes on interpretation", ""]
    caution = notes.fallback_caution((r["config"].code, r["config"].state, r["config"].lam,
                                      r["sets"]["exact"]["fallback"]["pta_table"]) for r in results)
    md += caution + [""] if caution else []
    n_d = sum(r["D"].estimate is not None for r in results)
    md += ["**Negative D.** " + notes.chance_note(len(flagged), n_d), "",
           "## Flagged: D < 0 with a 95% CI that excludes 0", ""]
    if not flagged:
        md += ["None.", ""]
    else:
        md += ["The exact-trained table does WORSE than the PTA-trained one here. Training-set failures = training shots with "
               "a flipped logical outcome, per channel.", "",
               "| code | state | λ | D | D 95% CI | train flips PTA / exact | train shots | histories PTA / exact tbl | "
               "fallback PTA-tbl / exact-tbl (exact test set) | disagree (exact test set) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in flagged:
            c, t, d, s = r["config"], r["train"], r["D"], r["sets"]["exact"]
            md.append(f"| {c.code} | \\|{c.state}⟩ | {c.lam:g} | {d.estimate:+.3f} | [{d.ci[0]:+.3f}, {d.ci[1]:+.3f}] | "
                      f"{t['flips']['pta']} / {t['flips']['exact']} | {t['shots']} | {t['histories']['pta_table']} / "
                      f"{t['histories']['exact_table']} | {s['fallback']['pta_table']:.4f} / {s['fallback']['exact_table']:.4f} | "
                      f"{s['disagree']:.4f} |")
        md.append("")
    md += ["## All diagnosed configs (exact test set)", "",
           "| code | state | λ | T2/T1 | mode | disagree | fallback PTA-tbl | fallback exact-tbl | events exact / PTA | D | flag |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        c, s, d = r["config"], r["sets"]["exact"], r["D"]
        ratio = "n/a" if r["events_ratio"] is None else f"{r['events_ratio']:.3f}"
        dd = "n/a" if d.estimate is None else f"{d.estimate:+.3f}"
        md.append(f"| {c.code} | \\|{c.state}⟩ | {c.lam:g} | {c.t2_over_t1:g} | {c.noise_mode} | {s['disagree']:.4f} | "
                  f"{s['fallback']['pta_table']:.4f} | {s['fallback']['exact_table']:.4f} | {ratio} | {dd} | "
                  f"{'D<0' if r['flag'] else ''} |")
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", default=["E1"], choices=["E1", "E2", "E3"])
    ap.add_argument("--out-csv", type=Path, default=ROOT / "results" / "processed" / "diagnostics.csv")
    ap.add_argument("--out-md", type=Path, default=ROOT / "results" / "processed" / "diagnostics.md")
    args = ap.parse_args(argv)
    lower_priority()
    sys.stdout.reconfigure(encoding="utf-8")
    settings = runner.Settings.from_common()
    pairs = pairs_of(campaign.enumerate_by_experiment(), set(args.experiments))
    results = []
    for i, (ce, cp) in enumerate(pairs, 1):
        done = all(runner.done_path(settings, runner.make_run_config(c, settings)).exists() for c in (ce, cp))
        if not done:
            continue
        results.append(diagnose_pair(ce, cp, settings))
        print(f"[{i}/{len(pairs)}] {ce.code}|{ce.state} lam={ce.lam:g} T2/T1={ce.t2_over_t1:g} {ce.noise_mode}", flush=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        w.writerows(csv_rows(results))
    args.out_md.write_text(render_md(results, len(pairs)), encoding="utf-8")
    print(f"wrote {args.out_csv} and {args.out_md}: {len(results)} pairs, {sum(r['flag'] for r in results)} flagged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
