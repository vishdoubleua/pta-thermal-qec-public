"""Classical (computational-basis) simulation of circuits that never leave the Z basis: the bit-flip repetition code.

Why this is exact: the bit-flip circuits contain only X, CNOT, Z-basis measurement and reset, so a computational-basis
input stays a classical mixture of basis states. On such diagonal states
  * the exact thermal-relaxation channel (dephasing o amplitude damping, any T2/T1) moves |1> to |0> with probability
    p_gamma and leaves |0> alone; the dephasing part, and the Z part of the T2 <= T1 mixture, act trivially;
  * the PTA flips the bit with probability p_x + p_y = p_gamma / 2 (its Z part acts trivially);
  * the reset approximation (Eq. 30) resets to |0> with probability 1 - q_plus.
So the populations follow a classical Markov chain and only these per-location probabilities matter.

Layering and noise placement are NOT re-implemented: the program is compiled from `scheduler.layerize` and
`scheduler.noise_placement`, in the same order as `scheduler.build_noisy_circuit` emits the Aer circuit (measurement
layers: channels before the measurements, then measure (+ reset); gate layers: gates, then channels).

Sampling: per noise location the number of affected shots is Binomial(shots, p) and the affected shots are a uniform
random subset of that size, which is the same distribution as an independent Bernoulli(p) per shot and lets
millions of shots be simulated per second. Seeds come from (configuration hash, batch index) in a namespace of their
own ('simulator': 'classical'), so they never coincide with the Aer seeds of the same configuration.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config as cfg
from . import noise, scheduler, simulator
from .codes import build_code
from .codes.base import CodeCircuit


def channel_probs(channel: str, tau: float, t2_over_t1: float = 1.0) -> tuple[float, float]:
    """(p_reset, p_flip) of one location of duration tau (units of T1) on a computational-basis bit."""
    T1, T2 = 1.0, t2_over_t1
    if channel == "exact":
        p_gamma, _ = noise.p_gamma_phi(tau, T1, T2)
        return p_gamma, 0.0
    if channel == "pta":
        p = noise.pta_probs(tau, T1, T2)
        return 0.0, p["X"] + p["Y"]
    if channel == "reset":
        return noise.reset_approx_weights(tau, T1, T2)["Reset"], 0.0
    raise ValueError(f"unknown channel {channel!r}")


def gad_kraus(p_gamma: float, n: float) -> list[np.ndarray]:
    """Generalised amplitude damping (excited-state fraction n of the equilibrium state): 1 -> 0 with probability
    (1 - n) p_gamma, 0 -> 1 with probability n p_gamma. Used by E6 (finite temperature) and its Aer validation."""
    a, b = np.sqrt(1 - n), np.sqrt(n)
    g = np.sqrt(p_gamma)
    return [a * np.array([[1, 0], [0, np.sqrt(1 - p_gamma)]], dtype=complex), a * np.array([[0, g], [0, 0]], dtype=complex),
            b * np.array([[np.sqrt(1 - p_gamma), 0], [0, 1]], dtype=complex), b * np.array([[0, 0], [g, 0]], dtype=complex)]


def thermal_probs(channel: str, tau: float, t2_over_t1: float = 1.0, excitation: float = 0.0) -> tuple[float, float, float]:
    """(p_reset, p_flip, p_set) of one location on a computational-basis bit with excited-state fraction `excitation`
    (E6). exact: generalised amplitude damping, i.e. disjoint events 'reset to 0' with (1 - n) p_gamma and 'set to 1' with
    n p_gamma (the dephasing part does not act on a classical circuit); pta: flips with p_x + p_y of the Pauli twirl of
    that channel (noise.pauli_twirl_probs of gad_kraus). excitation = 0 gives channel_probs exactly."""
    if excitation == 0.0:
        pr, pf = channel_probs(channel, tau, t2_over_t1)
        return pr, pf, 0.0
    p_gamma, _ = noise.p_gamma_phi(tau, 1.0, t2_over_t1)
    if channel == "exact":
        return (1 - excitation) * p_gamma, 0.0, excitation * p_gamma
    if channel == "pta":
        tw = noise.pauli_twirl_probs(gad_kraus(p_gamma, excitation))
        return 0.0, tw["X"] + tw["Y"], 0.0
    raise ValueError(f"excitation is defined for the exact and PTA channels only, not {channel!r}")


@dataclass(frozen=True)
class Step:
    op: str                 # 'x' | 'cx' | 'meas' | 'noise' | 'rflip' (E6 readout error) | 'flip2' (E6 2q depolarising)
    qubits: tuple[int, ...]
    clbit: int = -1         # meas only
    reset_after: bool = False
    p_reset: float = 0.0    # noise only
    p_flip: float = 0.0     # noise and rflip
    placement: int = -1     # noise only: index into the placement list
    p_set: float = 0.0      # noise only (E6 finite temperature): set the bit to 1
    p_pair: float = 0.0     # flip2 only: probability of each of (flip control), (flip target), (flip both)


@dataclass
class Program:
    cc: CodeCircuit
    steps: list[Step]
    n_qubits: int
    n_clbits: int
    placements: list[scheduler.Placement]


def compile_program(cc: CodeCircuit, lam: float, channel: str | None, noise_mode: str = "all_ops",
                    t2_over_t1: float = 1.0, jit_1q: bool = True, readout: float = 0.0, excitation: float = 0.0,
                    depol2: float = 0.0) -> Program:
    """Classical program with the scheduler's layers and placements, in the Aer emission order.

    E6 terms (all zero by default, which leaves the program unchanged):
      readout     flip of every recorded bit with this probability ('rflip' step right before each measurement);
      excitation  excited-state fraction n of a finite-temperature channel (see thermal_probs);
      depol2      bit-flip component of two-qubit depolarising noise after every CNOT ('flip2' step right after the gate,
                  before the layer's relaxation channel): control only, target only, both, each with probability 4q/15.
    """
    layers = scheduler.layerize(cc, lam, jit_1q)
    placements = scheduler.noise_placement(layers, cc.n_qubits, noise_mode, n_data=cc.n_data)
    by_layer: dict[int, list[tuple[int, scheduler.Placement]]] = {}
    for i, pl in enumerate(placements):
        by_layer.setdefault(pl.layer, []).append((i, pl))

    def noise_steps(L):
        out = []
        if channel is None:
            return out
        for i, pl in by_layer.get(L.index, []):
            pr, pf, ps = thermal_probs(channel, pl.tau, t2_over_t1, excitation)
            out.append(Step("noise", (pl.qubit,), p_reset=pr, p_flip=pf, placement=i, p_set=ps))
        return out

    def op_step(o):
        if o.name == "measure":
            return Step("meas", o.qubits, clbit=o.clbits[0], reset_after=o.reset_after)
        if o.name in ("x", "y"):            # Y = iXZ: on a basis state a bit flip (the phase is irrelevant)
            return Step("x", o.qubits)
        if o.name == "z":
            return None                     # no effect on a computational-basis state
        if o.name == "cx":
            return Step("cx", o.qubits)
        raise ValueError(f"{o.name!r} leaves the computational basis: not a classical circuit")

    def with_e6(ops):
        out = []
        for s in ops:
            if s.op == "meas" and readout > 0:
                out.append(Step("rflip", s.qubits, p_flip=readout))
            out.append(s)
            if s.op == "cx" and depol2 > 0:
                out.append(Step("flip2", s.qubits, p_pair=4 * depol2 / 15))
        return out

    steps: list[Step] = []
    for L in layers:
        ops = with_e6([s for s in (op_step(o) for o in L.ops) if s is not None])
        steps += (noise_steps(L) + ops) if L.kind == "meas" else (ops + noise_steps(L))
    return Program(cc, steps, cc.n_qubits, cc.n_clbits, placements if channel else [])


def run(prog: Program, shots: int, rng: np.random.Generator) -> np.ndarray:
    """uint8 bits (shots, n_clbits) in CodeCircuit clbit order, like simulator.simulate."""
    q = np.zeros((prog.n_qubits, shots), dtype=np.uint8)      # qubit-major: each row is contiguous
    bits = np.zeros((prog.n_clbits, shots), dtype=np.uint8)
    for s in prog.steps:
        if s.op == "noise":
            (a,) = s.qubits
            if s.p_set > 0:                  # reset to 0 and set to 1 are disjoint events of one location
                k = rng.binomial(shots, s.p_reset + s.p_set)
                if k:
                    idx = rng.choice(shots, size=k, replace=False)
                    m = rng.binomial(k, s.p_set / (s.p_reset + s.p_set))
                    q[a, idx[:m]] = 1
                    q[a, idx[m:]] = 0
            elif s.p_reset > 0:
                k = rng.binomial(shots, s.p_reset)
                if k:
                    q[a, rng.choice(shots, size=k, replace=False)] = 0
            if s.p_flip > 0:
                k = rng.binomial(shots, s.p_flip)
                if k:
                    q[a, rng.choice(shots, size=k, replace=False)] ^= 1
        elif s.op == "rflip":
            k = rng.binomial(shots, s.p_flip)
            if k:
                q[s.qubits[0], rng.choice(shots, size=k, replace=False)] ^= 1
        elif s.op == "flip2":
            c, t = s.qubits
            k = rng.binomial(shots, 3 * s.p_pair)
            if k:
                idx = rng.choice(shots, size=k, replace=False)
                kind = rng.integers(0, 3, size=k)        # 0: control only, 1: target only, 2: both
                q[c, idx[kind != 1]] ^= 1
                q[t, idx[kind != 0]] ^= 1
        elif s.op == "cx":
            c, t = s.qubits
            q[t] ^= q[c]
        elif s.op == "x":
            q[s.qubits[0]] ^= 1
        elif s.op == "meas":
            a = s.qubits[0]
            bits[s.clbit] = q[a]
            if s.reset_after:
                q[a] = 0
    return np.ascontiguousarray(bits.T)


# ------------------------------------------------------------------------------- configurations and seeds
def classical_hash(rc: simulator.RunConfig) -> str:
    """Hash of the configuration in the classical namespace (its seeds never coincide with the Aer seeds of rc)."""
    return cfg.config_hash({**rc.as_dict(), "simulator": "classical"})


def batch_seed(rc: simulator.RunConfig, batch_index: int) -> int:
    return simulator.batch_seed(classical_hash(rc), batch_index)


@lru_cache(maxsize=256)
def program_for(rc: simulator.RunConfig) -> Program:
    cc = build_code(rc.code, rc.state, rc.rounds)
    return compile_program(cc, rc.lam, rc.channel, rc.noise_mode, rc.t2_over_t1, rc.jit_1q)


def sample(rc: simulator.RunConfig, shots: int, batch_size: int = 1_000_000, first_batch: int = 0):
    """Yield (batch_index, seed, bits) for `shots` shots in batches; each batch has its own explicit seed."""
    if not rc.code.startswith("bitflip_rep"):
        raise ValueError(f"{rc.code} is not a classical circuit")
    prog = program_for(rc)
    done, b = 0, first_batch
    while done < shots:
        n = min(batch_size, shots - done)
        seed = batch_seed(rc, b)
        yield b, seed, run(prog, n, np.random.default_rng(seed))
        done += n
        b += 1
