"""Resumable experiment runner.

For every distinct configuration (code, state, lambda, channel, T2/T1, noise mode) of E1-E3:
  1. its decoder GROUP (same code, state, lambda, T2/T1, noise mode; the exact / PTA / reset configs of one group
     share it) needs two training sets, simulated once with role='train' and saved as bit-packed batches:
     `training_shots` PTA shots and `training_shots` exact-channel shots. The two lookup tables (Pauli-prior =
     PTA-trained, learned = exact-trained; identical basis-matched features, symmetric fallbacks) are fitted on them;
  2. test batches (role='test', `batch_size` shots each, seeds from (config hash, batch index)) are simulated and
     decoded until the Pauli-prior decoder (PTA-trained table) has `failure_target` failures or `shot_cap` shots;
  3. one row per configuration is appended to runs.csv.
Resumability: every batch is saved the moment it is simulated, a configuration is complete when its
`<config_hash>.done.json` marker exists (written atomically after the last batch is decoded), and a crash at any
point loses at most the batch in flight -- simulation is deterministic, so a resumed run reaches the same stop
point and the same row as an uninterrupted one. Completed configurations are skipped; a marker without a csv row
(crash between the two writes) just gets its row appended. Run one runner process per output directory.
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import campaign, config, simulator, stats
from .decoders import (Features, assert_no_overlap, failures, features, make_decoders, sample_features, table_decoder,
                       TextbookSteane)

STOP_DECODER = "pta_table"                   # the Pauli-prior decoder defines the stopping rule
RUNS_CSV = simulator.RAW_DIR / "runs.csv"
COLUMNS = [
    "config_hash", "experiment", "code", "state", "lam", "channel", "t2_over_t1", "noise_mode", "rounds",
    "git_commit", "git_dirty", "seed0", "n_batches", "batch_size", "shots", "stop_reason", "failure_target", "shot_cap",
    "failures_pta_table", "failures_exact_table", "failures_matching", "failures_textbook", "low_count",
    "fallback_pta_table", "fallback_exact_table",
    "failures_pta_table_all", "failures_exact_table_all", "fallback_pta_table_all", "fallback_exact_table_all",
    "train_hash_pta", "train_hash_exact", "train_shots", "train_sim_wall_s",
    "sim_wall_s", "shots_per_s", "elapsed_s", "timestamp",
]


@dataclass(frozen=True)
class Settings:
    batch_size: int
    shot_cap: int
    training_shots: int
    failure_target: int
    rounds: int
    out_dir: Path = simulator.RAW_DIR
    runs_csv: Path = RUNS_CSV
    supplementary_max_lam: float | None = None     # e.g. 2e-3: also all-stabiliser tables for Steane at lambda <= this

    def __post_init__(self):
        for name in ("batch_size", "shot_cap", "training_shots", "failure_target", "rounds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.shot_cap % self.batch_size or self.training_shots % self.batch_size:
            raise ValueError("shot_cap and training_shots must be multiples of batch_size (whole batches only)")

    @classmethod
    def from_common(cls, common: dict | None = None, **overrides) -> "Settings":
        c = common or config.load_common()
        base = dict(batch_size=c["batch_size"], shot_cap=c["shot_cap"], training_shots=c["training_shots"],
                    failure_target=c["failure_target"], rounds=c["rounds"])
        base.update(overrides)
        return cls(**base)


def should_stop(failures_so_far: int, shots_so_far: int, target: int, cap: int) -> str | None:
    """The stopping rule: 400 failures of the Pauli-prior decoder, else the shot cap."""
    if failures_so_far >= target:
        return "failures"
    if shots_so_far >= cap:
        return "cap"
    return None


def make_run_config(c: campaign.CampaignConfig, settings: Settings, role: str = "test") -> simulator.RunConfig:
    return simulator.RunConfig(c.code, c.state, c.lam, c.channel, c.t2_over_t1, c.noise_mode, settings.rounds, True, role)


def done_path(settings: Settings, rc: simulator.RunConfig) -> Path:
    return Path(settings.out_dir) / f"{rc.hash}.done.json"


def git_info() -> tuple[str, bool]:
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=20)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=20)
        if head.returncode != 0:
            return "unknown", False
        return head.stdout.strip(), bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


# ------------------------------------------------------------------------------------ csv
def _csv_hashes(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise RuntimeError(f"{path} has unexpected columns {reader.fieldnames}")
        return {r["config_hash"] for r in reader}


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})
        f.flush()
        os.fsync(f.fileno())


def ensure_csv_row(settings: Settings, row: dict) -> bool:
    """Append `row` unless runs.csv already has its config hash. Returns True if a row was written."""
    if row["config_hash"] in _csv_hashes(settings.runs_csv):
        return False
    append_row(settings.runs_csv, row)
    return True


# ---------------------------------------------------------------------------------- groups
@dataclass
class Group:
    key: tuple
    train: dict                      # channel -> Features (relevant stabilisers)
    decoders: dict                   # pta_table, exact_table, reference
    train_hash: dict
    train_sim_wall_s: float
    supplementary: dict | None = None


def group_key(c: campaign.CampaignConfig) -> tuple:
    return (c.code, c.state, c.lam, c.t2_over_t1, c.noise_mode)


def build_group(c: campaign.CampaignConfig, settings: Settings, backend=None, log=print,
                train_role: str = "train") -> Group:
    """train_role='train2', ... draws an independent second training seed (training-variance checks)."""
    train, train_hash = {}, {}
    for ch in ("pta", "exact"):
        rc = make_run_config(replace(c, channel=ch), settings, role=train_role)
        train_hash[ch] = rc.hash
        train[ch] = sample_features(rc, settings.training_shots, settings.batch_size, out_dir=settings.out_dir,
                                    backend=backend)
    cc, _ = simulator.prepare(make_run_config(c, settings))
    decoders = make_decoders(cc, c.lam, train["pta"], train["exact"], c.noise_mode, c.t2_over_t1)
    sup = None
    if (settings.supplementary_max_lam is not None and c.code == "steane" and c.lam <= settings.supplementary_max_lam):
        ref = TextbookSteane()
        all_train = {ch: sample_features(make_run_config(replace(c, channel=ch), settings, role=train_role),
                                         settings.training_shots, settings.batch_size, stabs="all",
                                         out_dir=settings.out_dir, backend=backend) for ch in ("pta", "exact")}
        sup = {"pta_table_all": table_decoder(all_train["pta"], ref, "PTA-trained, all stabilisers"),
               "exact_table_all": table_decoder(all_train["exact"], ref, "exact-trained, all stabilisers"),
               "train": all_train}
    return Group(group_key(c), train, decoders, train_hash, sum(f.sim_wall_s for f in train.values()), sup)


class GroupCache:
    """Keeps only the most recent group (configurations of one group are adjacent in the run order)."""

    def __init__(self):
        self.key, self.group = None, None

    def get(self, c, settings, backend=None, log=print) -> Group:
        if self.key != group_key(c):
            self.group, self.key = None, None
            self.group = build_group(c, settings, backend, log)
            self.key = group_key(c)
        return self.group


# ------------------------------------------------------------------------------- one config
def _test_stub(intervals) -> Features:
    return Features(np.zeros((0, 1), np.uint8), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.uint8),
                    "test", list(intervals), 1, "relevant")


def run_config(c: campaign.CampaignConfig, settings: Settings, cache: GroupCache | None = None, backend=None,
               experiment: str = "", log=print) -> dict:
    """Run (or resume, or skip) one configuration; returns its csv row plus 'status' in {'done', 'skipped'}."""
    rc = make_run_config(c, settings)
    marker = done_path(settings, rc)
    if marker.exists():
        row = json.loads(marker.read_text())
        mine = {"batch_size": settings.batch_size, "shot_cap": settings.shot_cap,
                "failure_target": settings.failure_target, "train_shots": settings.training_shots}
        stale = {k: (row[k], v) for k, v in mine.items() if int(row[k]) != v}
        if stale:
            raise RuntimeError(f"{c} is complete under different settings {stale} (stored, current); "
                               "use another --out-dir or delete its .done.json and runs.csv row to rerun it")
        ensure_csv_row(settings, row)
        return {**row, "status": "skipped"}
    t_start = time.perf_counter()
    cache = cache or GroupCache()
    group = cache.get(c, settings, backend, log)
    cc, _ = simulator.prepare(rc)
    names = dict(group.decoders)                                   # pta_table, exact_table, reference
    ref_name = "textbook" if c.code == "steane" else "matching"
    run_sup = group.supplementary is not None
    if run_sup:
        names["pta_table_all"] = group.supplementary["pta_table_all"]
        names["exact_table_all"] = group.supplementary["exact_table_all"]
    fails = {k: 0 for k in names}
    fallback = {k: 0.0 for k in names if k != "reference"}
    shots, sim_wall, intervals, b = 0, 0.0, [], 0
    while True:
        path = simulator.batch_path(settings.out_dir, rc, b)
        if path.exists():
            batch = simulator.load_batch(path)
            assert batch.rc == rc and batch.shots == settings.batch_size
        else:
            batch = simulator.run_batch(rc, b, settings.batch_size, backend)
            simulator.save_batch(path, batch)
        iv = [(batch.seed, batch.seed + batch.shots)]
        for name, dec in names.items():
            stabs = "all" if name.endswith("_all") else "relevant"
            feats = features(cc, batch.bits, stabs, "test", iv)
            flip, info = dec.predict(feats)
            fails[name] += int(failures(feats, flip).sum())
            if name in fallback:
                fallback[name] += info["fallback_fraction"] * batch.shots
        shots += batch.shots
        sim_wall += batch.wall_time
        intervals += iv
        b += 1
        reason = should_stop(fails[STOP_DECODER], shots, settings.failure_target, settings.shot_cap)
        if reason:
            break
    train_feats = list(group.train.values()) + (list(group.supplementary["train"].values()) if run_sup else [])
    assert_no_overlap(train_feats, [_test_stub(intervals)])
    commit, dirty = git_info()
    row = {
        "config_hash": rc.hash, "experiment": experiment, "code": c.code, "state": c.state, "lam": c.lam,
        "channel": c.channel, "t2_over_t1": c.t2_over_t1, "noise_mode": c.noise_mode, "rounds": settings.rounds,
        "git_commit": commit, "git_dirty": int(dirty), "seed0": simulator.batch_seed(rc.hash, 0), "n_batches": b,
        "batch_size": settings.batch_size, "shots": shots, "stop_reason": reason,
        "failure_target": settings.failure_target, "shot_cap": settings.shot_cap,
        "failures_pta_table": fails["pta_table"], "failures_exact_table": fails["exact_table"],
        f"failures_{ref_name}": fails["reference"],
        "low_count": int(min(fails["pta_table"], fails["exact_table"]) < stats.LOW_COUNT),
        "fallback_pta_table": fallback["pta_table"] / shots, "fallback_exact_table": fallback["exact_table"] / shots,
        "train_hash_pta": group.train_hash["pta"], "train_hash_exact": group.train_hash["exact"],
        "train_shots": settings.training_shots, "train_sim_wall_s": group.train_sim_wall_s,
        "sim_wall_s": sim_wall, "shots_per_s": shots / sim_wall if sim_wall > 0 else "",
        "elapsed_s": time.perf_counter() - t_start,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if run_sup:
        row.update({"failures_pta_table_all": fails["pta_table_all"], "failures_exact_table_all": fails["exact_table_all"],
                    "fallback_pta_table_all": fallback["pta_table_all"] / shots,
                    "fallback_exact_table_all": fallback["exact_table_all"] / shots})
    row = {k: row.get(k, "") for k in COLUMNS}                  # fixed schema: not-applicable columns are empty
    tmp = marker.with_name(marker.name + ".tmp")
    tmp.write_text(json.dumps(row))
    os.replace(tmp, marker)                                   # completion marker first ...
    ensure_csv_row(settings, row)                             # ... then the csv row (repaired on restart if lost)
    return {**row, "status": "done"}


# ----------------------------------------------------------------------------------- driver
def select(items, experiments=None, code=None, channel=None, lam=None, state=None, noise_mode=None,
           t2_over_t1=None):
    out = []
    for exp, c in items:
        if experiments and exp not in experiments:
            continue
        if code and c.code != code:
            continue
        if channel and c.channel not in ((channel,) if isinstance(channel, str) else tuple(channel)):
            continue
        if lam is not None and abs(c.lam - lam) > 1e-12:
            continue
        if state and c.state != state:
            continue
        if noise_mode and c.noise_mode != noise_mode:
            continue
        if t2_over_t1 is not None and abs(c.t2_over_t1 - t2_over_t1) > 1e-12:
            continue
        out.append((exp, c))
    return out


def run_all(items, settings: Settings, backend=None, limit: int | None = None, log=print) -> dict:
    cache = GroupCache()
    done = skipped = 0
    t0 = time.time()
    for i, (exp, c) in enumerate(items, 1):
        if limit is not None and done >= limit:
            break
        row = run_config(c, settings, cache, backend, exp, log)
        if row["status"] == "skipped":
            skipped += 1
            continue
        done += 1
        log(f"[{i}/{len(items)}] {exp} {c.code}|{c.state} lam={c.lam:g} {c.channel} T2/T1={c.t2_over_t1:g} {c.noise_mode}: "
            f"{row['shots']} shots ({row['stop_reason']}), failures PTA-table {row['failures_pta_table']} / "
            f"exact-table {row['failures_exact_table']}, {row['elapsed_s']:.0f}s")
    return {"done": done, "skipped": skipped, "elapsed_s": time.time() - t0}


def per_shot_failures(c: campaign.CampaignConfig, settings: Settings, group: Group | None = None, backend=None,
                      n_batches: int | None = None) -> dict[str, np.ndarray]:
    """Recompute the per-shot failure bits of every decoder of the group from the SAVED test batches of `c`.

    Returns {'pta_table', 'exact_table', 'reference'} (+ the all-stabiliser tables if the group has them) -> bool
    arrays over the same shots, in batch order: the paired data of the bootstrap in src/stats.py. The number of
    batches is the completed run's (from its marker), or all consecutive saved batches. Nothing is simulated.
    """
    rc = make_run_config(c, settings)
    group = group or build_group(c, settings, backend)
    cc, _ = simulator.prepare(rc)
    if n_batches is None:
        marker = done_path(settings, rc)
        if marker.exists():
            n_batches = int(json.loads(marker.read_text())["n_batches"])
        else:
            n_batches = 0
            while simulator.batch_path(settings.out_dir, rc, n_batches).exists():
                n_batches += 1
    if n_batches == 0:
        raise FileNotFoundError(f"no saved test batches for {c}")
    names = dict(group.decoders)
    if group.supplementary is not None:
        names["pta_table_all"] = group.supplementary["pta_table_all"]
        names["exact_table_all"] = group.supplementary["exact_table_all"]
    parts = {k: [] for k in names}
    for b in range(n_batches):
        batch = simulator.load_batch(simulator.batch_path(settings.out_dir, rc, b))
        iv = [(batch.seed, batch.seed + batch.shots)]
        for name, dec in names.items():
            feats = features(cc, batch.bits, "all" if name.endswith("_all") else "relevant", "test", iv)
            parts[name].append(failures(feats, dec.predict(feats)[0]))
    return {k: np.concatenate(v) for k, v in parts.items()}
