"""Mutation check for the Step 8 decoder plumbing (NOT part of the default pytest run).

Each mutation breaks one rule in src/decoders, runs the relevant tests and requires them to FAIL; the sources
are restored afterwards (and verified byte-for-byte). Usage:  python scripts/mutation_check_decoders.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STIM = ROOT / "src" / "decoders" / "stim_circuit.py"
EVENTS = ROOT / "src" / "decoders" / "events.py"
TABLE = ROOT / "src" / "decoders" / "table.py"

MUTATIONS = [
    ("stim: no noise before measurements", STIM,
     "            p = noise.pta_probs(pl.tau, 1.0, t2_over_t1)\n",
     "            if pl.role == 'pre_meas':\n                i += 1\n                continue\n"
     "            p = noise.pta_probs(pl.tau, 1.0, t2_over_t1)\n",
     "stim_pta_statistics and bitflip_rep_d3"),
    ("stim: X and Z probabilities swapped (visible only at T2 != T1)", STIM,
     '[max(p["X"], 0.0), max(p["Y"], 0.0), max(p["Z"], 0.0)]',
     '[max(p["Z"], 0.0), max(p["Y"], 0.0), max(p["X"], 0.0)]',
     "stim_pta_statistics and 0.5"),
    ("events: final detector not xored with the last round", EVENTS,
     "        cols.append(raw ^ syn[:, cc.rounds - 1, k])", "        cols.append(raw)",
     "matching_corrects_every_single_fault and bitflip_rep_d3"),
    ("events: rounds not differenced", EVENTS,
     "cols.append(syn[:, r, k] if r == 0 else syn[:, r, k] ^ syn[:, r - 1, k])", "cols.append(syn[:, r, k])",
     "events_layout"),
    ("table: ties decided as 1 instead of falling back", TABLE,
     "        decided = seen & (n1 != n0)", "        decided = seen",
     "table_majority_ties"),
]


SUMMARY = ROOT / "results" / "processed" / "mutation_summary.json"


def record(key: str, total: int, missed: int) -> None:
    """Merge this script's outcome into results/processed/mutation_summary.json (used by make_all.py for the paper)."""
    import json
    data = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}
    data[key] = {"total": total, "caught": total - missed, "missed_or_skipped": missed}
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")


def main() -> int:
    originals = {p: p.read_text(encoding="utf-8") for p in {m[1] for m in MUTATIONS}}
    missed = 0
    try:
        for name, path, old, new, sel in MUTATIONS:
            src = originals[path]
            if src.count(old) != 1:
                print(f"SKIPPED {name}: pattern not found exactly once")
                missed += 1
                continue
            path.write_text(src.replace(old, new), encoding="utf-8")
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/test_decoders.py", "-k", sel],
                               cwd=ROOT, capture_output=True, text=True)
            caught = r.returncode != 0
            missed += not caught
            print(("CAUGHT " if caught else "MISSED ") + f"{name} | " + (r.stdout.strip().splitlines() or [""])[-1])
            path.write_text(src, encoding="utf-8")
    finally:
        for p, t in originals.items():
            p.write_text(t, encoding="utf-8")
    assert all(p.read_text(encoding="utf-8") == t for p, t in originals.items())
    print(f"restored; missed/skipped: {missed}")
    record("decoders", len(MUTATIONS), missed)
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
