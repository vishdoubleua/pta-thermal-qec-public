"""Mutation check for the scheduler/code builders (NOT part of the default pytest run).

Each mutation breaks one rule in the source, runs the relevant tests, and requires them to
FAIL; the source is restored afterwards (and verified byte-for-byte). Usage:

    python scripts/mutation_check.py

Exit code 0 only if every mutation was caught and all files were restored.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHED = ROOT / "src" / "scheduler.py"
BASE = ROOT / "src" / "codes" / "base.py"

# (name, file, exact text to replace, replacement, pytest -k expression that must then fail)
MUTATIONS = [
    ("noise after measurement (meas layer)", SCHED,
     "            if channel:\n                for pl in pls:\n                    qc.append(noise_op(pl), [pl.qubit])\n"
     "            for o in L.ops:\n                qc.append(o.operation, list(o.qubits), list(o.clbits))\n"
     "                if o.reset_after:\n                    qc.reset(o.qubits[0])\n",
     "            for o in L.ops:\n                qc.append(o.operation, list(o.qubits), list(o.clbits))\n"
     "                if o.reset_after:\n                    qc.reset(o.qubits[0])\n"
     "            if channel:\n                for pl in pls:\n                    qc.append(noise_op(pl), [pl.qubit])\n",
     "precedes or retired"),
    ("idle qubits in meas layer get half duration", SCHED,
     'out.append(Placement(L.index, q, "pre_meas" if q in measured else "idle_meas", L.duration))',
     'out.append(Placement(L.index, q, "pre_meas" if q in measured else "idle_meas", '
     'L.duration if q in measured else L.duration / 2))',
     "idle_qubits"),
    ("barriers ignored by scheduler", SCHED,
     '        if name == "barrier":\n            barriers.append(len(ops))\n            continue\n',
     '        if name == "barrier":\n            continue\n',
     "rounds_plus_one"),
    ("no barrier emitted before round measurement", BASE,
     "        qc.barrier()      # all gates of the round finish before ANY ancilla is measured\n", "",
     "rounds_plus_one"),
    ("retired qubits not skipped", SCHED,
     "        live = [q for q in range(n_qubits) if q not in retired or L.index <= retired[q]]",
     "        live = list(range(n_qubits))",
     "nothing_acts or identical_placement"),
    ("gate layer duration = sum instead of max", SCHED,
     "            layers.append(Layer(len(layers), m, kind, gsel, dur.of(kind)))",
     "            layers.append(Layer(len(layers), m, kind, gsel, sum(dur.of(k) for k in {o.kind for o in gsel})))",
     "layering or parallel"),
    ("gate layers serialised (1q and 2q split)", SCHED,
     '        gsel = [o for o in ops if moment[o.idx] == m and o.kind != "meas"]\n',
     '        gsel = [o for o in ops if moment[o.idx] == m and o.kind == "2q"]\n',
     "layering"),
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
                print(f"SKIPPED {name}: pattern not found exactly once (source changed?)")
                missed += 1
                continue
            path.write_text(src.replace(old, new), encoding="utf-8")
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/test_scheduler.py", "-k", sel],
                               cwd=ROOT, capture_output=True, text=True)
            caught = r.returncode != 0
            missed += not caught
            tail = (r.stdout.strip().splitlines() or [""])[-1]
            print(("CAUGHT " if caught else "MISSED ") + f"{name} | {tail}")
            path.write_text(src, encoding="utf-8")
    finally:
        for p, t in originals.items():
            p.write_text(t, encoding="utf-8")
    assert all(p.read_text(encoding="utf-8") == t for p, t in originals.items())
    print(f"restored; missed/skipped: {missed}")
    record("scheduler_builders", len(MUTATIONS), missed)
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
