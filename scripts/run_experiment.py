"""Run E1-E3: resumable, E1 first, one runs.csv row per configuration.

    python scripts/run_experiment.py                       # everything left to do (skips completed configs)
    python scripts/run_experiment.py --dry-run             # list configs, completion status, worst-case hours
    python scripts/run_experiment.py --experiments E1 --code steane --limit 3
    python scripts/run_experiment.py --supplementary       # also all-stabiliser tables for Steane at lambda <= 2e-3

Overrides (--shot-cap, --training-shots, --failure-target, --batch-size, --out-dir, --runs-csv) exist for tests and
pilots; the defaults come from experiments/configs/common.yaml. Never starts anything but the requested work; a
full campaign is expected to take tens of hours, so check the estimate with --dry-run before launching it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, runner, simulator  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", choices=["E1", "E2", "E3"])
    ap.add_argument("--code")
    ap.add_argument("--state")
    ap.add_argument("--channel", nargs="+", choices=["exact", "pta", "reset"])
    ap.add_argument("--lam", type=float)
    ap.add_argument("--noise-mode", choices=["all_ops", "meas_only"])
    ap.add_argument("--t2-over-t1", type=float)
    ap.add_argument("--limit", type=int, help="stop after this many NEW configurations")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--supplementary", action="store_true", help="Steane, lambda <= 2e-3: all-stabiliser tables too")
    ap.add_argument("--shot-cap", type=int)
    ap.add_argument("--training-shots", type=int)
    ap.add_argument("--failure-target", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--out-dir", type=Path, default=simulator.RAW_DIR)
    ap.add_argument("--runs-csv", type=Path)
    args = ap.parse_args(argv)

    over = {k: v for k, v in dict(shot_cap=args.shot_cap, training_shots=args.training_shots,
                                  failure_target=args.failure_target, batch_size=args.batch_size).items() if v}
    settings = runner.Settings.from_common(out_dir=args.out_dir,
                                           runs_csv=args.runs_csv or (args.out_dir / "runs.csv"),
                                           supplementary_max_lam=2e-3 if args.supplementary else None, **over)
    items = runner.select(campaign.enumerate_by_experiment(), args.experiments, args.code, args.channel, args.lam,
                          args.state, args.noise_mode, args.t2_over_t1)
    if args.dry_run:
        complete = [runner.done_path(settings, runner.make_run_config(c, settings)).exists() for _, c in items]
        print(f"{len(items)} configurations selected, {sum(complete)} complete, {len(items) - sum(complete)} to do")
        pilot = json.loads((ROOT / "results" / "raw" / "pilot.json").read_text())
        rates = {tuple(k.split("|")): v for k, v in pilot["rates_per_code_shots_per_s"].items()}
        todo = [c for (_, c), d in zip(items, complete) if not d]
        if todo:
            h = campaign.hours_with_group_training(todo, rates, settings.shot_cap, settings.training_shots)
            print(f"worst-case time for the remaining {len(todo)} configs "
                  f"(all to the cap, both training sets per group, pilot rates): {h:.1f} h")
        for (exp, c), d in list(zip(items, complete))[:40]:
            print(f"  {'done' if d else 'todo'}  {exp} {c.code}|{c.state} lam={c.lam:g} {c.channel} "
                  f"T2/T1={c.t2_over_t1:g} {c.noise_mode}")
        if len(items) > 40:
            print(f"  ... {len(items) - 40} more")
        return 0
    summary = runner.run_all(items, settings, limit=args.limit)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
