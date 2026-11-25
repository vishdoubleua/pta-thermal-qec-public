"""Aer statevector simulation in seeded batches + bit-packed storage.

* The scheduled circuit (src/scheduler.py) is submitted to Aer exactly as built: no Qiskit
  transpile, no optimisation level, no noise model, and Aer's own gate fusion / qubit
  truncation switched off. Channels are explicit labelled instructions in the circuit.
* Per-shot bits come from `memory=True` and are converted from Qiskit's little-endian strings
  to the CodeCircuit clbit layout (`memory_to_bits`; `CodeCircuit.split` -> syndromes, data).
* Seeds: `batch_seed(config_hash, batch_index)` -> 62-bit integer. Aer seeds shot i with
  seed + i (verified in tests), so two batches overlap iff their seeds are within `shots` of
  each other; 62-bit hash seeds make that astronomically unlikely. Aer's results do not depend
  on the number of threads, so the core count never changes the data.
* All CPU cores: `max_parallel_shots = max_parallel_threads = os.cpu_count()` (shot parallelism;
  the 13-qubit state itself is too small to parallelise).
* Storage: one compressed .npz per (config, batch) with the bits packed 8 per byte.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import qiskit
import qiskit_aer
from qiskit_aer import AerSimulator

from . import config as cfg
from . import scheduler
from .codes import CodeCircuit, build_code, memory_to_bits

RAW_DIR = Path(__file__).resolve().parent.parent / "results" / "raw"
SEED_BITS = 62


# ------------------------------------------------------------------ configuration
@dataclass(frozen=True)
class RunConfig:
    """One simulated configuration. `role` ('test' | 'train') keeps the learned decoder's
    training shots on different seeds from the evaluation shots (it is part of the hash)."""
    code: str
    state: str
    lam: float
    channel: str | None
    t2_over_t1: float = 1.0
    noise_mode: str = "all_ops"
    rounds: int = 3
    jit_1q: bool = True
    role: str = "test"

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def hash(self) -> str:
        return cfg.config_hash(self.as_dict())


def batch_seed(config_hash: str, batch_index: int) -> int:
    """Explicit seed derived from (config hash, batch index)."""
    if batch_index < 0:
        raise ValueError("batch_index must be >= 0")
    digest = hashlib.sha256(f"{config_hash}|{batch_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << SEED_BITS) - 1)


@lru_cache(maxsize=64)
def prepare(rc: RunConfig) -> tuple[CodeCircuit, scheduler.NoisyCircuit]:
    cc = build_code(rc.code, rc.state, rc.rounds)
    nc = scheduler.build_noisy_circuit(cc, rc.lam, rc.channel, rc.noise_mode, rc.t2_over_t1, rc.jit_1q)
    return cc, nc


# --------------------------------------------------------------------- simulation
def make_backend(workers: int | None = None) -> AerSimulator:
    n = workers or os.cpu_count() or 1
    return AerSimulator(method="statevector", max_parallel_threads=n, max_parallel_shots=n,
                        fusion_enable=False, enable_truncation=False)


_BACKEND: AerSimulator | None = None


def default_backend() -> AerSimulator:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = make_backend()
    return _BACKEND


def simulate(nc: scheduler.NoisyCircuit, shots: int, seed: int,
             backend: AerSimulator | None = None) -> np.ndarray:
    """Run the scheduled circuit as-is; return uint8 bits (shots, n_clbits) in clbit order."""
    backend = backend or default_backend()
    result = backend.run(nc.circuit, shots=shots, memory=True, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(f"Aer failed: {result.status}")
    return memory_to_bits(result.get_memory(), nc.circuit.num_clbits)


@dataclass
class Batch:
    rc: RunConfig
    batch_index: int
    seed: int
    bits: np.ndarray
    wall_time: float

    @property
    def shots(self) -> int:
        return self.bits.shape[0]

    @property
    def shots_per_s(self) -> float:
        return self.shots / self.wall_time


def run_batch(rc: RunConfig, batch_index: int, shots: int,
              backend: AerSimulator | None = None) -> Batch:
    _, nc = prepare(rc)
    seed = batch_seed(rc.hash, batch_index)
    t0 = time.perf_counter()
    bits = simulate(nc, shots, seed, backend)
    return Batch(rc, batch_index, seed, bits, time.perf_counter() - t0)


# ------------------------------------------------------------------------ storage
def batch_path(out_dir: Path | str, rc: RunConfig, batch_index: int) -> Path:
    return Path(out_dir) / f"{rc.hash}_b{batch_index:05d}.npz"


def save_batch(path: Path | str, batch: Batch) -> Path:
    """Bit-packed compressed .npz, written atomically (temp file then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        packed=np.packbits(batch.bits, axis=1),          # big-endian bit order inside each byte
        n_clbits=np.int64(batch.bits.shape[1]),
        shots=np.int64(batch.shots),
        seed=np.int64(batch.seed),
        batch_index=np.int64(batch.batch_index),
        wall_time=np.float64(batch.wall_time),
        config_hash=np.array(batch.rc.hash),
        config_json=np.array(json.dumps(batch.rc.as_dict(), sort_keys=True)),
        versions=np.array(json.dumps({"qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
                                      "numpy": np.__version__})),
    )
    os.replace(tmp, path)
    return path


def load_batch(path: Path | str) -> Batch:
    with np.load(path, allow_pickle=False) as z:
        n, shots = int(z["n_clbits"]), int(z["shots"])
        bits = np.unpackbits(z["packed"], axis=1, count=n)
        assert bits.shape == (shots, n)
        rc = RunConfig(**json.loads(str(z["config_json"])))
        assert rc.hash == str(z["config_hash"])
        return Batch(rc, int(z["batch_index"]), int(z["seed"]), bits, float(z["wall_time"]))
