"""Stage 5: population-based predictors of the channel effect B for the bit-flip repetition code (no free parameters,
never fitted to an exact B).

B = log10(p_PTA / p_exact) for a FIXED decoder (the parity-feature MAP with the PTA prior, or PyMatching), as in
src/bitflip_exact.pattern_lers.

Level 0 (data-only mean field, generalises B_naive = -t log10 2, t = (d + 1) / 2):
    each data qubit i flips under the twirl with some probability q and under the exact channel with 2 P1_i q, where
    P1_i = x_i is its prepared population of |1>; failure needs t data flips (any t of the d qubits), so
        p_exact / p_PTA = sum_{|S| = t} prod_{i in S} 2 P1_i / C(d, t) = 2^t C(h, t) / C(d, t),
    B_0 = -log10 of that; undefined (+inf) when h < t (no data-only failing set at leading order). Independent of lambda.

Level 1 (leading-order fault-path model):
    * locations = every noise location of the scheduled circuit (src/classical.compile_program: data and ancilla, all
      layers), in program order;
    * a fault at a location flips that qubit's bit there. The circuit is a classical CNOT circuit with resets after the
      ancilla measurements, so a fault set's record is the noiseless record XOR the single-fault effects;
    * first-order flip probability of a location: twirl p_gamma / 2 (the PTA program's flip probability);
      exact p_gamma * P1, with P1 in {0, 1} the noiseless population of |1> of that qubit at that location (the bit flips
      only if it is 1; all measured bits are Z-basis bits);
    * the fixed decoder fails on a fault set if its estimate on the resulting record != the prepared logical value
      (a tie counts 1/2);
    * per channel, the prediction is the sum over failing sets of size k of the product of their probabilities, at the
      smallest k with a nonzero sum (the twirl: the minimum failing weight of the decoder; the exact channel: the
      smallest weight among locations with P1 = 1), searched up to k_max;
    * B_1 = log10(p_twirl / p_exact).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from . import classical
from .bitflip_exact import failure_weight
from .codes import build_code


# ------------------------------------------------------------------------------------------------- level 0
def level0_B(x) -> float:
    """B_0 = -log10(2^t C(h, t) / C(d, t)); +inf when h < t."""
    d, h = len(x), int(sum(int(b) for b in x))
    t = (d + 1) // 2
    if h < t:
        return math.inf
    return -(t * math.log10(2) + math.log10(math.comb(h, t) / math.comb(d, t)))


# ------------------------------------------------------------------------------------------------- level 1
@dataclass
class Locations:
    qubit: np.ndarray        # (N,)
    value: np.ndarray        # (N,) noiseless population of |1> (0 or 1) at the location
    p_twirl: np.ndarray      # (N,) flip probability under the PTA
    p_exact: np.ndarray      # (N,) first-order flip probability under the exact channel = p_gamma * value
    effect: np.ndarray       # (N,) int64: record-index XOR mask of a single fault there
    record0: int             # record index of the noiseless record
    n_data: int


def clbit_weights(cc) -> np.ndarray:
    """Record index (src/bitflip_exact.record_index) contribution of each clbit; all are distinct powers of two, so the
    record index of a bit vector is the XOR (= sum) of the weights of its ones."""
    d, R = cc.n_data, cc.rounds
    S, X = 1 << (d - 1), 1 << d
    w = np.zeros(cc.n_clbits, dtype=np.int64)
    for r, row in enumerate(cc.syndrome_bits):
        for j, c in enumerate(row):
            w[c] = (1 << j) * S ** (R - 1 - r) * X
    for i, c in enumerate(cc.data_bits):
        w[c] = 1 << i
    return w


def _noiseless(prog: classical.Program):
    """Noiseless value of the located qubit at every noise step, and the noiseless clbits."""
    q = [0] * prog.n_qubits
    bits = [0] * prog.n_clbits
    vals = []
    for s in prog.steps:
        if s.op == "noise":
            vals.append(q[s.qubits[0]])
        elif s.op == "x":
            q[s.qubits[0]] ^= 1
        elif s.op == "cx":
            q[s.qubits[1]] ^= q[s.qubits[0]]
        elif s.op == "meas":
            bits[s.clbit] = q[s.qubits[0]]
            if s.reset_after:
                q[s.qubits[0]] = 0
        else:
            raise ValueError(f"step {s.op!r} not supported by the fault-path model")
    return vals, bits


def _effect(prog: classical.Program, start: int, qubit: int) -> list[int]:
    """Clbits flipped by a single bit flip of `qubit` at program step `start` (propagated through the CNOTs; a reset
    after a measurement removes it)."""
    diff = {qubit}
    flipped = []
    for s in prog.steps[start + 1:]:
        if s.op == "cx":
            c, t = s.qubits
            if c in diff:
                diff ^= {t}
        elif s.op == "meas":
            a = s.qubits[0]
            if a in diff:
                flipped.append(s.clbit)
                if s.reset_after:
                    diff.discard(a)
    return flipped


def locations(code: str, state: str, lam: float, rounds: int = 3, noise_mode: str = "all_ops") -> Locations:
    cc = build_code(code, state, rounds)
    pp = classical.compile_program(cc, lam, "pta", noise_mode)
    pe = classical.compile_program(cc, lam, "exact", noise_mode)
    if [(s.op, s.qubits) for s in pp.steps] != [(s.op, s.qubits) for s in pe.steps]:
        raise AssertionError("PTA and exact programs differ in structure")
    vals, bits0 = _noiseless(pe)
    w = clbit_weights(cc)
    rec0 = int(sum(int(w[c]) for c, b in enumerate(bits0) if b))
    q, v, ptw, pex, eff = [], [], [], [], []
    k = 0
    for i, (a, b) in enumerate(zip(pp.steps, pe.steps)):
        if b.op != "noise":
            continue
        q.append(b.qubits[0])
        v.append(vals[k])
        ptw.append(a.p_flip)
        pex.append(b.p_reset * vals[k])
        eff.append(int(sum(int(w[c]) for c in _effect(pe, i, b.qubits[0]))))
        k += 1
    return Locations(np.array(q), np.array(v), np.array(ptw), np.array(pex), np.array(eff, dtype=np.int64), rec0,
                     cc.n_data)


def _combos(n: int, k: int, chunk: int = 1 << 20):
    it = itertools.combinations(range(n), k)
    while True:
        block = np.fromiter(itertools.chain.from_iterable(itertools.islice(it, chunk)), dtype=np.int64)
        if block.size == 0:
            return
        yield block.reshape(-1, k)


def failing_sum(loc: Locations, decisions: np.ndarray, L: int, p: np.ndarray, k: int, max_sets: float = 2e9):
    """(sum over failing fault sets of size k, among locations with p > 0, of prod p; number of failing sets;
    number of sets examined)."""
    idx = np.flatnonzero(p > 0)
    n = len(idx)
    if math.comb(n, k) > max_sets:
        raise ValueError(f"C({n}, {k}) fault sets exceed the limit")
    eff, pr = loc.effect[idx], p[idx]
    tot, n_fail, n_sets = 0.0, 0.0, 0
    for c in _combos(n, k):
        rec = np.full(len(c), loc.record0, dtype=np.int64)
        w = np.ones(len(c))
        for j in range(k):
            rec ^= eff[c[:, j]]
            w *= pr[c[:, j]]
        f = failure_weight(decisions[rec], L)
        tot += float((w * f).sum())
        n_fail += float(f.sum())
        n_sets += len(c)
    return tot, n_fail, n_sets


def leading_order(loc: Locations, decisions: np.ndarray, L: int, channel: str, k_max: int = 6) -> dict:
    """Smallest fault-set size k with a nonzero weighted failing sum for `channel` ('twirl' | 'exact')."""
    p = loc.p_twirl if channel == "twirl" else loc.p_exact
    for k in range(1, k_max + 1):
        if math.comb(int((p > 0).sum()), k) == 0:
            break
        tot, n_fail, n_sets = failing_sum(loc, decisions, L, p, k)
        if tot > 0:
            return {"p": tot, "k": k, "n_failing_sets": n_fail, "n_sets": n_sets}
    return {"p": 0.0, "k": None, "n_failing_sets": 0.0, "n_sets": 0}


def level1(code: str, state: str, lam: float, decisions: np.ndarray, L: int, rounds: int = 3, k_max: int = 6) -> dict:
    loc = locations(code, state, lam, rounds)
    tw = leading_order(loc, decisions, L, "twirl", k_max)
    ex = leading_order(loc, decisions, L, "exact", k_max)
    B = math.log10(tw["p"] / ex["p"]) if tw["p"] > 0 and ex["p"] > 0 else (math.inf if tw["p"] > 0 else math.nan)
    return {"B": B, "twirl": tw, "exact": ex, "n_locations": int(len(loc.qubit)),
            "n_locations_P1": int((loc.value == 1).sum())}
