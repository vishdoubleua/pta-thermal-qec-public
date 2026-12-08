"""Stage 5, secondary (out of sample, no adjustments): the level-1 fault-path predictor of B applied to the phase-flip
and Steane circuits with the REDUCED-STATE RULE (docs/decisions.md, Stage 5 entry).

  * locations: every channel placement of the scheduled circuit (the PAULI_CHANNEL_1 instructions of
    src/decoders/stim_circuit.pta_stim_circuit, in circuit order);
  * relevance: a deterministic X and a deterministic Z fault at each location are propagated through the Cliffords
    (stim.FlipSimulator, no stabiliser randomisation) to the flips of every measurement; the record of a fault set is
    the noiseless reference record XOR the flips, and the decoder's features (detection events of the basis-matched
    stabilisers, final data syndrome, raw logical bit) are computed from it with the project's own feature code.
    A location is
      Z-basis-relevant  if its X fault changes the features and its Z fault does not (Y = X Z acts as X);
      X-basis-relevant  if its Z fault changes the features and its X fault does not;
      irrelevant        if neither does (it can never change a failure, so it is dropped);
      mixed             otherwise (reported; the prediction is then undefined);
  * weights: Z-basis-relevant: twirl p_x + p_y, exact p_gamma * P1, P1 = Z-basis |1> population of the noiseless
    single-qubit reduced state (stim.TableauSimulator.peek_z: 0 / 1 if deterministic, 1/2 otherwise);
    X-basis-relevant: twirl p_y + p_z, exact (1 - sqrt(1 - p_gamma)(1 - 2 p_phi)) / 2 (the same for |+> and |->) if
    the reduced state is diagonal in the X basis: an X eigenstate (peek_x != 0) or maximally mixed (an equal mixture of
    the two; the only other single-qubit marginal of a stabiliser state); otherwise (a pure non-X eigenstate)
    undefined (reported);
  * failing sets: the reference decoder (PyMatching on the PTA DEM / textbook Hamming) applied to the fault set's
    features; per channel the sum over failing sets of size k of the product of weights at the smallest k with a nonzero
    sum; B_1 = log10(p_twirl / p_exact).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import stim

from . import noise
from .codes import build_code
from .decoders import failures, features, pta_stim_circuit, reference_decoder

ANNOTATIONS = ("DETECTOR", "OBSERVABLE_INCLUDE", "TICK", "QUBIT_COORDS", "SHIFT_COORDS")


def analyse(code: str, state: str, lam: float, t2_over_t1: float = 1.0, noise_mode: str = "all_ops", rounds: int = 3):
    cc = build_code(code, state, rounds)
    circ, rec_clbit = pta_stim_circuit(cc, lam, noise_mode, t2_over_t1)
    from . import scheduler
    placements = scheduler.build_noisy_circuit(cc, lam, "pta", noise_mode, t2_over_t1).placements
    insts = []                      # stim merges consecutive channels into one instruction: one location per target
    for ins in circ:
        if ins.name == "PAULI_CHANNEL_1":
            insts += [stim.CircuitInstruction("PAULI_CHANNEL_1", [t], ins.gate_args_copy()) for t in ins.targets_copy()]
        else:
            insts.append(ins)
    N = sum(ins.name == "PAULI_CHANNEL_1" for ins in insts)
    assert N == len(placements)
    # ---- noiseless reduced states at every location
    tab = stim.TableauSimulator(seed=0)
    pz, px, py, qubit = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N, dtype=int)
    k = 0
    for ins in insts:
        if ins.name == "PAULI_CHANNEL_1":
            q = ins.targets_copy()[0].value
            qubit[k], pz[k], px[k], py[k] = q, tab.peek_z(q), tab.peek_x(q), tab.peek_y(q)
            k += 1
        elif ins.name not in ANNOTATIONS:
            tab.do(ins)
    # ---- single-fault measurement flips: shots 0..N-1 = X fault, N..2N-1 = Z fault
    sim = stim.FlipSimulator(batch_size=2 * N, disable_stabilizer_randomization=True, num_qubits=circ.num_qubits)
    k = 0
    for ins in insts:
        if ins.name == "PAULI_CHANNEL_1":
            for pauli, shot in (("X", k), ("Z", N + k)):
                mask = np.zeros((circ.num_qubits, 2 * N), dtype=bool)
                mask[qubit[k], shot] = True
                sim.broadcast_pauli_errors(pauli=pauli, mask=mask)
            k += 1
        elif ins.name not in ANNOTATIONS:
            sim.do(ins)
    flips = sim.get_measurement_flips(bit_packed=False).T.astype(np.uint8)       # (2N, n_meas), record order
    fx, fz = flips[:N], flips[N:]
    ref = circ.reference_sample().astype(np.uint8)
    a = dict(cc=cc, placements=placements, qubit=qubit, peek_z=pz, peek_x=px, peek_y=py, fx=fx, fz=fz, ref=ref,
             rec_clbit=np.asarray(rec_clbit), lam=lam, t2_over_t1=t2_over_t1, noise_mode=noise_mode)
    f0 = feature_vector(a, np.zeros((1, fx.shape[1]), dtype=np.uint8))
    a["gx"] = feature_vector(a, fx) ^ f0          # effect of each single fault on the decoder's features
    a["gz"] = feature_vector(a, fz) ^ f0
    return a


def _features(a, flips: np.ndarray):
    cc = a["cc"]
    bits = np.zeros((len(flips), cc.n_clbits), dtype=np.uint8)
    bits[:, a["rec_clbit"]] = flips ^ a["ref"][None, :]
    return features(cc, bits, "relevant", "test", [(0, len(flips))])


def feature_vector(a, flips: np.ndarray) -> np.ndarray:
    """(rows, n) uint8: detection events, final-syndrome bits and the raw logical bit of each record."""
    f = _features(a, flips)
    nf = len(a["cc"].final_check_stabs)
    fs = ((f.final_syn[:, None] >> np.arange(nf)) & 1).astype(np.uint8)
    return np.concatenate([f.events, fs, f.y[:, None]], axis=1)


def classify(a) -> dict:
    nx, nz = a["gx"].any(1), a["gz"].any(1)            # relevance is judged on the decoder's features
    kind = np.where(nx & ~nz, "Z", np.where(nz & ~nx, "X", np.where(~nx & ~nz, "none", "mixed")))
    N = len(kind)
    tw, ex = np.zeros(N), np.full(N, np.nan)
    eff = np.zeros_like(a["fx"])
    for i, pl in enumerate(a["placements"]):
        p = noise.pta_probs(pl.tau, 1.0, a["t2_over_t1"])
        pg, pphi = noise.p_gamma_phi(pl.tau, 1.0, a["t2_over_t1"])
        if kind[i] == "Z":
            tw[i] = p["X"] + p["Y"]
            P1 = 0.5 if a["peek_z"][i] == 0 else (1.0 if a["peek_z"][i] < 0 else 0.0)
            ex[i] = pg * P1
            eff[i] = a["fx"][i]
        elif kind[i] == "X":
            tw[i] = p["Y"] + p["Z"]
            mixed = a["peek_x"][i] == 0 and a["peek_y"][i] == 0 and a["peek_z"][i] == 0
            if a["peek_x"][i] != 0 or mixed:          # X-diagonal: an X eigenstate, or I/2 (an equal mixture of them)
                ex[i] = (1 - math.sqrt(1 - pg) * (1 - 2 * pphi)) / 2
            eff[i] = a["fz"][i]
        elif kind[i] == "none":
            tw[i] = ex[i] = 0.0
    return {"kind": kind, "twirl": tw, "exact": ex, "effect": eff}


def _fails(a, sets_eff: np.ndarray, decoder) -> np.ndarray:
    """Failure (bool) of the reference decoder on records = reference XOR the given measurement flips (rows)."""
    f = _features(a, sets_eff)
    return failures(f, decoder.predict(f)[0]).astype(bool)


def leading(a, cls, decoder, channel: str, k_max: int = 5, chunk: int = 200_000) -> dict:
    w = cls["twirl"] if channel == "twirl" else cls["exact"]
    idx = np.flatnonzero(w > 0)
    eff, pr = cls["effect"][idx], w[idx]
    for k in range(1, k_max + 1):
        if math.comb(len(idx), k) > 5e7:
            return {"p": math.nan, "k": None, "note": f"C({len(idx)}, {k}) sets exceed the limit"}
        tot, nf = 0.0, 0
        it = itertools.combinations(range(len(idx)), k)
        while True:
            c = np.fromiter(itertools.chain.from_iterable(itertools.islice(it, chunk)), dtype=np.int64).reshape(-1, k)
            if not len(c):
                break
            e = np.bitwise_xor.reduce(eff[c], axis=1) if k > 1 else eff[c[:, 0]]
            f = _fails(a, e, decoder)
            tot += float(np.prod(pr[c], axis=1)[f].sum())
            nf += int(f.sum())
        if tot > 0:
            return {"p": tot, "k": k, "n_failing_sets": nf}
    return {"p": 0.0, "k": None, "n_failing_sets": 0}


def level1_ext(code: str, state: str, lam: float, t2_over_t1: float = 1.0, noise_mode: str = "all_ops") -> dict:
    a = analyse(code, state, lam, t2_over_t1, noise_mode)
    cls = classify(a)
    kinds = {k: int((cls["kind"] == k).sum()) for k in ("Z", "X", "none", "mixed")}
    undefined_x = int(((cls["kind"] == "X") & np.isnan(cls["exact"])).sum())
    out = {"code": code, "state": state, "lam": lam, "t2_over_t1": t2_over_t1, "kinds": kinds,
           "x_relevant_not_x_eigenstate": undefined_x}
    if kinds["mixed"] or undefined_x:
        return {**out, "B1": math.nan, "undefined": True}
    dec = reference_decoder(a["cc"], lam, noise_mode, t2_over_t1)
    tw, ex = leading(a, cls, dec, "twirl"), leading(a, cls, dec, "exact")
    B = math.log10(tw["p"] / ex["p"]) if tw["p"] > 0 and ex["p"] > 0 else (math.inf if tw["p"] > 0 else math.nan)
    return {**out, "B1": B, "undefined": False, "twirl": tw, "exact": ex}
