"""Stage 4: run the Aer part of E7 (phase-flip T2/T1 sweep) and E8 (Steane, data-only / ancilla-only noise).

    python scripts/stage4_run.py --dry-run            # measure the missing simulation rates and estimate the time
    python scripts/stage4_run.py                      # run (resumable; completed configurations are skipped)

Configurations come from experiments/configs/E7_phaseflip_t2t1.yaml and E8_data_ancilla.yaml and run with the existing
runner and settings (src/runner.py: per-state tables, failure target, shot cap, training size from common.yaml). The
E7 configurations at T2/T1 = 1.0 are the E1 runs: same configuration hash, so they are found complete and reused.
Creating results/processed/stage4_PAUSE stops the run after the current configuration. The bit-flip part of E8 runs
with the classical simulator (scripts/e8_bitflip_classical.py).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, runner, simulator  # noqa: E402

PROCESSED = ROOT / "results" / "processed"
PAUSE = PROCESSED / "stage4_PAUSE"
EXPERIMENTS = ("E7", "E8")


def items():
    out = []
    for e in EXPERIMENTS:
        for c in campaign._experiment_configs(e):
            out.append((e, c))
    key = lambda x: (x[0], x[1].code, x[1].state, x[1].lam, x[1].t2_over_t1, x[1].noise_mode, x[1].channel)  # noqa: E731
    return sorted(out, key=key)


def is_done(c, settings) -> bool:
    return runner.done_path(settings, runner.make_run_config(c, settings)).exists()


def train_done(c, settings) -> bool:
    n = math.ceil(settings.training_shots / settings.batch_size)
    from dataclasses import replace
    return all(simulator.batch_path(settings.out_dir, runner.make_run_config(replace(c, channel=ch), settings, "train"), b).exists()
               for ch in ("pta", "exact") for b in range(n))


def measure_rate(c, shots=2000, warmup=200) -> float:
    rc = runner.make_run_config(c, runner.Settings.from_common(), role="pilot")
    _, nc = simulator.prepare(rc)
    simulator.simulate(nc, warmup, seed=1)
    t = time.perf_counter()
    simulator.simulate(nc, shots, seed=2)
    return shots / (time.perf_counter() - t)


def dry_run(settings) -> dict:
    its = items()
    todo = [(e, c) for e, c in its if not is_done(c, settings)]
    pilot = json.loads((ROOT / "results" / "raw" / "pilot.json").read_text())["rates_per_code_shots_per_s"]
    rates = {}
    measured = {}
    for _, c in todo:
        for ch in (c.channel, "pta", "exact"):
            probe = campaign.CampaignConfig(c.code, c.state, c.lam, ch, c.t2_over_t1, c.noise_mode)
            k = (c.code, probe.rate_key, c.noise_mode)
            if k in measured:
                continue
            measured[k] = measure_rate(probe)
    # worst case: every test config to the cap, every group's two missing training sets
    secs_test = sum(settings.shot_cap / measured[(c.code, c.rate_key, c.noise_mode)] for _, c in todo)
    groups = {}
    for _, c in todo:
        groups.setdefault((c.code, c.state, c.lam, c.t2_over_t1, c.noise_mode), c)
    secs_train = 0.0
    for g, c in groups.items():
        if train_done(c, settings):
            continue
        for ch in ("pta", "exact"):
            probe = campaign.CampaignConfig(c.code, c.state, c.lam, ch, c.t2_over_t1, c.noise_mode)
            secs_train += settings.training_shots / measured[(c.code, probe.rate_key, c.noise_mode)]
    # likely: shots needed for the failure target, from the E1 failure rate of the same (code, state, lambda), all_ops
    runs = pd.read_csv(ROOT / "results" / "raw" / "runs.csv", dtype={"state": str})
    e1 = runs[(runs.experiment == "E1")]
    secs_likely = 0.0
    for _, c in todo:
        m = e1[(e1.code == c.code) & (e1.state == c.state) & ((e1.lam - c.lam).abs() < 1e-12) & (e1.channel == ("pta" if c.channel == "pta" else "exact"))]
        p = float(m.failures_pta_table.iloc[0] / m.shots.iloc[0]) if len(m) and m.failures_pta_table.iloc[0] > 0 else 0.0
        need = settings.shot_cap if p == 0 else min(settings.shot_cap, math.ceil(settings.failure_target / p / settings.batch_size) * settings.batch_size)
        secs_likely += need / measured[(c.code, c.rate_key, c.noise_mode)]
    out = {"n_items": len(its), "n_todo": len(todo), "n_done_reused": len(its) - len(todo),
           "n_groups_needing_training": sum(1 for c in groups.values() if not train_done(c, settings)),
           "worst_case_hours": (secs_test + secs_train) / 3600, "worst_case_test_hours": secs_test / 3600,
           "training_hours": secs_train / 3600, "likely_hours": (secs_likely + secs_train) / 3600,
           "measured_rates_shots_per_s": {"|".join(k): v for k, v in measured.items()},
           "by_experiment": {e: sum(1 for x, _ in todo if x == e) for e in EXPERIMENTS},
           "pilot_reference_rates": {k: v for k, v in pilot.items() if k.startswith(("phaseflip", "steane"))}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    settings = runner.Settings.from_common()
    if args.dry_run:
        out = dry_run(settings)
        (PROCESSED / "stage4_dry_run.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return 0
    cache = runner.GroupCache()
    its = items()
    t0 = time.perf_counter()
    for i, (e, c) in enumerate(its, 1):
        if PAUSE.exists():
            print(f"pause file present: stopping before item {i}", flush=True)
            return 0
        row = runner.run_config(c, settings, cache, None, e, log=lambda *_: None)
        print(f"[{i}/{len(its)}] {e} {c.code} |{c.state}> lam={c.lam:g} T2/T1={c.t2_over_t1:g} {c.noise_mode} {c.channel}: "
              f"{row['status']} shots={row['shots']} fails PTA tbl={row['failures_pta_table']} exact tbl={row['failures_exact_table']} "
              f"({(time.perf_counter() - t0) / 3600:.2f} h)", flush=True)
    print("stage 4 Aer runs complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
