"""Run the E1 campaign (default) or E2 + E3 in order, with the 8 h projection checkpoint (long-run safeguard).

    python scripts/e1_campaign.py [--checkpoint-hours 8] [--limit-hours 40]
    python scripts/e1_campaign.py --experiments E2 E3 --limit-hours 30

Order: bitflip d3, phaseflip d3, bitflip d5, phaseflip d5, bitflip d7, Steane; each code's whole lambda sweep (all states,
exact + PTA) completes before the next code starts. Resumable (completed configs are skipped). After `--checkpoint-hours`
of running it writes results/processed/e1_checkpoint.json (completed configs vs the dry-run worst-case estimate for the
same configs, and the projected total E1 time). If the projection exceeds `--limit-hours` it stops after the current
config (nothing is killed mid-config) and writes the same file with "paused": true. Creating the file
results/processed/e1_PAUSE also stops it after the current config.
Only the requested experiments are ever selected; configs shared with earlier experiments are tagged with their first
experiment and are reused (skipped when complete), never repeated.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import campaign, runner  # noqa: E402

CODE_ORDER = ("bitflip_rep_d3", "phaseflip_rep_d3", "bitflip_rep_d5", "phaseflip_rep_d5", "bitflip_rep_d7", "steane")
PROCESSED = ROOT / "results" / "processed"


def ordered_items(items, experiments=("E1",)):
    rank = {c: i for i, c in enumerate(CODE_ORDER)}
    sel = [x for x in items if x[0] in experiments]
    if tuple(experiments) == ("E1",):
        assert {c.code for _, c in sel} == set(CODE_ORDER), "E1 code list changed"
        return sorted(sel, key=lambda x: rank[x[1].code])     # stable: keeps the group-adjacent order inside a code
    order = {e: i for i, e in enumerate(experiments)}          # E2 before E3: all of one experiment first
    return sorted(sel, key=lambda x: order[x[0]])              # stable: keeps the group-adjacent order inside it


def projection(settings, rates, items, done_flags, elapsed_s):
    """Completed configs vs the dry-run estimate for the SAME configs; total = elapsed + remaining estimate x ratio."""
    done = [c for (_, c), d in zip(items, done_flags) if d]
    todo = [c for (_, c), d in zip(items, done_flags) if not d]
    est_done = campaign.hours_with_group_training(done, rates, settings.shot_cap, settings.training_shots) if done else 0.0
    est_todo = campaign.hours_with_group_training(todo, rates, settings.shot_cap, settings.training_shots) if todo else 0.0
    ratio = (elapsed_s / 3600.0) / est_done if est_done else None
    proj_remaining = est_todo * ratio if ratio is not None else None
    return {"configs_total": len(items), "configs_done_this_run": len(done), "configs_todo": len(todo),
            "elapsed_h": elapsed_s / 3600.0, "dry_run_estimate_done_h": est_done, "dry_run_estimate_todo_h": est_todo,
            "actual_over_estimate": ratio, "projected_remaining_h": proj_remaining,
            "projected_total_h": None if proj_remaining is None else elapsed_s / 3600.0 + proj_remaining}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint-hours", type=float, default=8.0)
    ap.add_argument("--limit-hours", type=float, default=40.0)
    ap.add_argument("--experiments", nargs="+", default=["E1"], choices=["E1", "E2", "E3"],
                    help="E1 (default) in code order, or e.g. E2 E3 (in that order); checkpoint/pause files are named "
                         "after the experiments: results/processed/<e1|e2_e3>_checkpoint.json and <...>_PAUSE")
    args = ap.parse_args(argv)
    tag = "_".join(e.lower() for e in args.experiments)
    checkpoint_file, pause_file = PROCESSED / f"{tag}_checkpoint.json", PROCESSED / f"{tag}_PAUSE"
    settings = runner.Settings.from_common()
    rates = {tuple(k.split("|")): v for k, v in
             json.loads((ROOT / "results" / "raw" / "pilot.json").read_text())["rates_per_code_shots_per_s"].items()}
    items = ordered_items(campaign.enumerate_by_experiment(), tuple(args.experiments))
    is_done = lambda c: runner.done_path(settings, runner.make_run_config(c, settings)).exists()
    already = [is_done(c) for _, c in items]
    print(f"{'+'.join(args.experiments)}: {len(items)} configs, {sum(already)} already complete", flush=True)
    cache = runner.GroupCache()
    t0 = time.time()
    checkpointed = False
    ran = []
    for i, (exp, c) in enumerate(items, 1):
        if pause_file.exists():
            print(f"pause file present: stopping before config {i}", flush=True)
            break
        row = runner.run_config(c, settings, cache, None, exp, print)
        if row["status"] != "skipped":
            ran.append(c)
            print(f"[{i}/{len(items)}] {exp} {c.code}|{c.state} lam={c.lam:g} {c.channel}: {row['shots']} shots "
                  f"({row['stop_reason']}), failures PTA-table {row['failures_pta_table']} / exact-table "
                  f"{row['failures_exact_table']}, low_count {row['low_count']}, {row['elapsed_s']:.0f}s", flush=True)
        elapsed = time.time() - t0
        if not checkpointed and elapsed >= args.checkpoint_hours * 3600:
            flags = [is_done(cc) and cc in set(ran) for _, cc in items]       # configs completed in THIS invocation
            remaining = [(e, cc) for (e, cc), d in zip(items, [is_done(cc) for _, cc in items]) if not d]
            p = projection(settings, rates, [x for x, f in zip(items, flags) if f] + remaining,
                           [True] * sum(flags) + [False] * len(remaining), elapsed)
            p["paused"] = bool(p["projected_total_h"] is not None and p["projected_total_h"] > args.limit_hours)
            p["limit_h"] = args.limit_hours
            checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_file.write_text(json.dumps(p, indent=2))
            print("CHECKPOINT", json.dumps(p), flush=True)
            checkpointed = True
            if p["paused"]:
                print("projection exceeds the limit: paused after the current config", flush=True)
                return 3
    print(f"{'+'.join(args.experiments)} finished: {len(ran)} configs run in {(time.time() - t0) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
