"""Exact likelihoods, exact MAP decoders and exact logical error rates for the bit-flip repetition code (Stage 2).

The bit-flip circuits are classical (src/classical.py), so every measurement record has an exactly computable
probability under each channel model. The program compiled by `classical.compile_program` (the scheduler's layers and
placements, validated against Aer in Stage 1) is cut into one segment per syndrome round plus the final data readout:

  * a round starts with every ancilla in 0 (initially, or reset after the previous round's measurement) and ends with
    the round's ancilla measurements; nothing acts on an ancilla after its measurement within the round. So the full
    state after the round's measurement layer is (data bits, syndrome bits), and the round is a matrix
        T_r[D_in, s, D_out] = P(syndrome s, data D_out at the end of round r | data D_in at its start);
  * the final segment gives F[D_in, x] = P(raw data readout x | data D_in) (retired ancillas receive nothing).
  * P(record = (s_0, ..., s_{R-1}, x) | hypothesis h) = e_0^T T_0^h[s_0] ... T_{R-1}^h[s_{R-1}] F^h[:, x], where the
    hypothesis h is the prepared logical value: the circuits of |0_L> and |1_L> differ (preparation X layer), and each
    hypothesis uses its own circuit.
Matrices are built by evolving the full classical state (2^(2d-1) bit patterns) through the segment, so the segment
structure is the only assumption; `likelihood_direct` (a per-record forward pass over full states with conditioning on
every measurement) and `brute_force_likelihoods` (summation over every noise realisation of a small circuit) are
independent checks used by the tests.

Decoders (all with a uniform prior over the logical value unless marked ORACLE), as logical estimates per record:
  full_<prior>    argmax_h P_prior(record | h): exact MAP on the full record incl. the raw final data bits;
  parity_<prior>  MAP on the parity features only (detection events and final data syndrome, i.e. the record up to
                  complementing all data bits, which is what the lookup tables see): the flip f(phi) maximises
                  sum over z in {x, ~x} of P_prior(s, z | h = parity(z) xor f); estimate = parity(x) xor f;
  oracle_parity_<prior>_<L>  ORACLE (knows the prepared state L, like a table trained on one logical state):
                  estimate = L if P_prior(s, x | L) >= P_prior(s, ~x | L) else 1 - L. Never a headline number;
  majority        majority of the raw final data bits;
  any1            1 if any raw final data bit is 1.
Exact ties (relative difference <= 1e-12) are broken at random: an enumerated rate counts a tie as half a failure.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import classical
from .codes import build_code

TIE_RTOL = 1e-12


# ------------------------------------------------------------------------------------------ program segments
def _round_of_clbit(cc, clbit: int) -> int | None:
    for r, row in enumerate(cc.syndrome_bits):
        if clbit in row:
            return r
    return None


def segments(prog: classical.Program) -> list[list[classical.Step]]:
    """[round 0 steps, ..., round R-1 steps, final-readout steps]; each round segment ends with its last ancilla
    measurement."""
    cc = prog.cc
    last = {}
    for i, s in enumerate(prog.steps):
        if s.op == "meas":
            r = _round_of_clbit(cc, s.clbit)
            if r is not None:
                last[r] = i
    if sorted(last) != list(range(cc.rounds)):
        raise ValueError("every round must end with ancilla measurements")
    cuts = [last[r] + 1 for r in range(cc.rounds)]
    segs, start = [], 0
    for c in cuts:
        segs.append(prog.steps[start:c])
        start = c
    segs.append(prog.steps[start:])
    # checks of the segment assumptions: no ancilla measurement outside its round, ancilla untouched after it
    for r, seg in enumerate(segs[:-1]):
        measured = set()
        for s in seg:
            if s.op == "meas":
                if _round_of_clbit(cc, s.clbit) != r:
                    raise ValueError("data measured inside a syndrome round")
                measured.add(s.qubits[0])
            elif measured & set(s.qubits):
                raise ValueError("an ancilla is acted on after its measurement in the same round")
    for s in segs[-1]:
        if s.op == "meas" and s.clbit not in cc.data_bits:
            raise ValueError("ancilla measured in the final segment")
        if s.op != "meas" and any(q >= cc.n_data for q in s.qubits):
            raise ValueError("an ancilla is acted on in the final segment")
    return segs


# --------------------------------------------------------------------------------- state-space evolution
def _apply(P: np.ndarray, s: classical.Step, n_qubits: int) -> np.ndarray:
    """One step on a batch of distributions over full classical states (columns = 2^n bit patterns).
    Measurements are not conditioned here (the caller reads the measured bits from the final state)."""
    N = 1 << n_qubits
    idx = np.arange(N)
    if s.op in ("noise", "rflip"):
        (a,) = s.qubits
        b = 1 << a
        i1 = idx[(idx & b) != 0]
        i0 = i1 ^ b
        if s.p_reset > 0 or s.p_set > 0:        # disjoint: 1 -> 0 with p_reset, 0 -> 1 with p_set
            a0, a1 = P[:, i0].copy(), P[:, i1].copy()
            P[:, i0] = (1 - s.p_set) * a0 + s.p_reset * a1
            P[:, i1] = (1 - s.p_reset) * a1 + s.p_set * a0
        if s.p_flip > 0:
            a0, a1 = P[:, i0].copy(), P[:, i1].copy()
            P[:, i0] = (1 - s.p_flip) * a0 + s.p_flip * a1
            P[:, i1] = (1 - s.p_flip) * a1 + s.p_flip * a0
        return P
    if s.op == "flip2":
        c, t = s.qubits
        p = s.p_pair
        bc, bt = 1 << c, 1 << t
        return (1 - 3 * p) * P + p * (P[:, idx ^ bc] + P[:, idx ^ bt] + P[:, idx ^ bc ^ bt])
    if s.op == "x":
        return P[:, idx ^ (1 << s.qubits[0])]
    if s.op == "cx":
        c, t = s.qubits
        return P[:, idx ^ (((idx >> c) & 1) << t)]
    if s.op == "meas":
        return P
    raise ValueError(s.op)


@dataclass
class Model:
    """Exact record likelihoods of one circuit (one hypothesis, one channel)."""
    d: int
    rounds: int
    T: list[np.ndarray]      # T[r][D_in, s, D_out]
    F: np.ndarray            # F[D_in, x]

    @property
    def n_syn(self) -> int:
        return 1 << (self.d - 1)

    @property
    def n_x(self) -> int:
        return 1 << self.d


def build_model(prog: classical.Program) -> Model:
    cc = prog.cc
    d, n = cc.n_data, cc.n_qubits
    X, S = 1 << d, 1 << (d - 1)
    segs = segments(prog)
    T = []
    for seg in segs[:-1]:
        P = np.zeros((X, 1 << n))
        P[np.arange(X), np.arange(X)] = 1.0               # data D_in, ancillas 0
        for s in seg:
            P = _apply(P, s, n)
        T.append(P.reshape(X, S, X))                       # state index = D + 2^d * (ancilla bits)
    P = np.zeros((X, 1 << n))
    P[np.arange(X), np.arange(X)] = 1.0
    for s in segs[-1]:
        P = _apply(P, s, n)
    if np.abs(P[:, X:]).max() > 0:
        raise AssertionError("final segment touched an ancilla")
    return Model(d, cc.rounds, T, P[:, :X].copy())


def model_for(code: str, h: str, lam: float, channel: str, noise_mode: str = "all_ops", t2_over_t1: float = 1.0,
              rounds: int = 3, readout: float = 0.0, excitation: float = 0.0, depol2: float = 0.0) -> Model:
    cc = build_code(code, h, rounds)
    return build_model(classical.compile_program(cc, lam, channel, noise_mode, t2_over_t1, readout=readout,
                                                 excitation=excitation, depol2=depol2))


# ------------------------------------------------------------------------------------ record likelihoods
def record_index(s_list, x, d: int) -> np.ndarray:
    """Flat record index ((s_0 * S + s_1) * S + ...) * 2^d + x."""
    S, X = 1 << (d - 1), 1 << d
    idx = np.zeros_like(np.asarray(x), dtype=np.int64)
    for s in s_list:
        idx = idx * S + np.asarray(s, dtype=np.int64)
    return idx * X + np.asarray(x, dtype=np.int64)


def records_from_bits(cc, bits: np.ndarray) -> np.ndarray:
    """Record index of each shot of (shots, n_clbits) classical bits (CodeCircuit clbit layout)."""
    syn, data = cc.split(bits)
    w_s = 1 << np.arange(cc.n_anc, dtype=np.int64)
    w_x = 1 << np.arange(cc.n_data, dtype=np.int64)
    s_list = [(syn[:, r, :].astype(np.int64) * w_s).sum(1) for r in range(cc.rounds)]
    x = (data.astype(np.int64) * w_x).sum(1)
    return record_index(s_list, x, cc.n_data)


def likelihood_chunks(m: Model):
    """Yield (s_0, array (S, ..., S, 2^d)) of P(record | model) for every record with that first syndrome, in record
    order. All records together: S^R * 2^d values."""
    start = m.T[0][0]                                      # (S, X): D_in = 0
    for s0 in range(m.n_syn):
        A = start[s0][None, :]                             # (1, X)
        for r in range(1, m.rounds):
            A = np.einsum("aD,DsE->asE", A, m.T[r]).reshape(-1, m.n_x)
        yield s0, (A @ m.F).reshape((m.n_syn,) * (m.rounds - 1) + (m.n_x,))


def all_likelihoods(m: Model) -> np.ndarray:
    return np.concatenate([L.ravel() for _, L in likelihood_chunks(m)])


def likelihood_direct(prog: classical.Program, bits: np.ndarray) -> float:
    """Independent check: forward pass over full states for ONE record (clbit-ordered bits), conditioning on every
    measurement and resetting where the circuit resets."""
    n = prog.n_qubits
    N = 1 << n
    idx = np.arange(N)
    P = np.zeros((1, N))
    P[0, 0] = 1.0
    for s in prog.steps:
        if s.op == "meas":
            a = s.qubits[0]
            P[:, ((idx >> a) & 1) != bits[s.clbit]] = 0.0
            if s.reset_after:
                b = 1 << a
                i1 = idx[(idx & b) != 0]
                P[:, i1 ^ b] += P[:, i1]
                P[:, i1] = 0.0
        else:
            P = _apply(P, s, n)
    return float(P.sum())


def brute_force_likelihoods(prog: classical.Program) -> dict[tuple, float]:
    """Sum over every noise realisation (each location fires or not) of a SMALL circuit: record (tuple of clbits) ->
    probability. Exponential in the number of noise locations; for tests only."""
    noise_idx = [i for i, s in enumerate(prog.steps) if s.op == "noise"]
    k = len(noise_idx)
    if k > 24:
        raise ValueError("too many noise locations for brute force")
    combos = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(bool)        # (2^k, k)
    weight = np.ones(1 << k)
    q = np.zeros((prog.n_qubits, 1 << k), dtype=np.uint8)
    bits = np.zeros((prog.n_clbits, 1 << k), dtype=np.uint8)
    pos = {i: j for j, i in enumerate(noise_idx)}
    for i, s in enumerate(prog.steps):
        if s.op == "noise":
            fire = combos[:, pos[i]]
            p = s.p_reset if s.p_reset > 0 else s.p_flip
            weight *= np.where(fire, p, 1 - p)
            a = s.qubits[0]
            if s.p_reset > 0:
                q[a, fire] = 0
            elif s.p_flip > 0:
                q[a, fire] ^= 1
        elif s.op == "cx":
            q[s.qubits[1]] ^= q[s.qubits[0]]
        elif s.op == "x":
            q[s.qubits[0]] ^= 1
        elif s.op == "meas":
            bits[s.clbit] = q[s.qubits[0]]
            if s.reset_after:
                q[s.qubits[0]] = 0
    out: dict[tuple, float] = {}
    for col in range(1 << k):
        key = tuple(int(v) for v in bits[:, col])
        out[key] = out.get(key, 0.0) + float(weight[col])
    return out


# ------------------------------------------------------------------------------------------------ decoders
def _parity(x: np.ndarray, d: int) -> np.ndarray:
    p = np.zeros_like(x)
    for i in range(d):
        p ^= (x >> i) & 1
    return p


def _decide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """0 if a > b, 1 if b > a, 2 if tied (relative difference <= TIE_RTOL)."""
    tie = np.abs(a - b) <= TIE_RTOL * np.maximum(np.abs(a), np.abs(b))
    out = np.where(b > a, 1, 0).astype(np.uint8)
    out[tie] = 2
    return out


def parity_decisions(l0: np.ndarray, l1: np.ndarray, d: int) -> np.ndarray:
    """Parity-feature MAP (uniform logical prior) on rows of likelihoods with the data pattern on the last axis:
    l_h[row, x] = P(s, x | logical h). The flip f maximises P(s, x | h = par(x) ^ f) + P(s, ~x | h = par(~x) ^ f);
    estimate = par(x) ^ f (2 = tie)."""
    X = 1 << d
    par = _parity(np.arange(X), d)[None, :]
    xc = np.arange(X) ^ (X - 1)
    rows = np.arange(l0.shape[0])[:, None]
    g = []
    for f in (0, 1):
        hx = (par ^ f)                                                           # (1, X)
        hc = (par[:, xc] ^ f)
        g.append(np.where(hx == 0, l0, l1) + np.where(hc == 0, l0[rows, xc[None, :]], l1[rows, xc[None, :]]))
    f_star = _decide(g[0], g[1])                                                 # 0 / 1 / tie
    return np.where(f_star == 2, 2, par ^ f_star).astype(np.uint8)


DECODERS = ("full_exact", "full_pta", "parity_exact", "parity_pta", "majority", "any1",
            "oracle_parity_exact_0", "oracle_parity_exact_1", "oracle_parity_pta_0", "oracle_parity_pta_1")


def decisions_chunk(lik: dict, d: int) -> dict[str, np.ndarray]:
    """Logical estimates (0, 1, or 2 = tie) of every decoder for one chunk of records.
    lik[(prior, h)] = likelihood array with the data pattern x on the LAST axis."""
    X = 1 << d
    shape = lik[("exact", 0)].shape
    par = _parity(np.arange(X), d)[None, :]
    flat = lambda a: a.reshape(-1, X)                                            # noqa: E731
    xc = np.arange(X) ^ (X - 1)                                                  # complement of every pattern
    out = {}
    for prior in ("exact", "pta"):
        l0, l1 = flat(lik[(prior, 0)]), flat(lik[(prior, 1)])
        out[f"full_{prior}"] = _decide(l0, l1).reshape(shape)
        lh = np.stack([l0, l1])                                                  # (2, rows, X)
        out[f"parity_{prior}"] = parity_decisions(l0, l1, d).reshape(shape)
        for L in (0, 1):
            lL = lh[L]
            dec = _decide(lL, lL[:, xc])                     # 0: x at least as likely as ~x under L (strictly)
            est = np.where(dec == 0, L, np.where(dec == 1, 1 - L, 2)).astype(np.uint8)
            out[f"oracle_parity_{prior}_{L}"] = est.reshape(shape)
    ones = np.zeros(X, dtype=np.int64)
    for i in range(d):
        ones += (np.arange(X) >> i) & 1
    out["majority"] = np.broadcast_to((ones > d // 2).astype(np.uint8), shape).copy()
    out["any1"] = np.broadcast_to((ones > 0).astype(np.uint8), shape).copy()
    return out


def failure_weight(est: np.ndarray, L: int) -> np.ndarray:
    """Expected failure of a logical estimate for prepared value L (a tie counts one half)."""
    return np.where(est == 2, 0.5, (est != L).astype(float))


# ------------------------------------------------------------------------------------------ closed forms
def data_noise_durations(code: str, state: str, lam: float, noise_mode: str = "all_ops", rounds: int = 3,
                         after_preparation: bool = False) -> np.ndarray:
    """Channel duration (units of T1) on each data qubit, summed over its scheduled placements in program order.
    after_preparation=True counts only the placements after that qubit's preparation X gate (the gates are scheduled
    just in time, so a data qubit whose first CNOT comes later is still in 0 during the earlier layers)."""
    cc = build_code(code, state, rounds)
    prog = classical.compile_program(cc, lam, "exact", noise_mode)
    prepared = set() if after_preparation and state == "1" else set(range(cc.n_data))
    tot = np.zeros(cc.n_data)
    for s in prog.steps:
        if s.op == "x":
            prepared.add(s.qubits[0])
        elif s.op == "noise":
            q = s.qubits[0]
            if q < cc.n_data and q in prepared:
                tot[q] += prog.placements[s.placement].tau
    return tot


def _poisson_binomial(p: np.ndarray) -> np.ndarray:
    dist = np.array([1.0])
    for pi in p:
        dist = np.convolve(dist, [1 - pi, pi])
    return dist


def closed_form_ler(code: str, state: str, lam: float, channel: str, decoder: str, noise_mode: str = "all_ops",
                    rounds: int = 3) -> float:
    """Exact logical error rate of 'any1' or 'majority' on the raw final data bits. Data qubits are only CNOT controls,
    so each evolves independently.
      exact channel: a data qubit prepared in 1 still reads 1 with probability exp(-T_i), T_i = its channel duration
        AFTER its preparation X gate (before it, it is in 0, where relaxation does nothing); one in 0 always reads 0;
      PTA: each data bit is flipped with probability (1 - exp(-T_i)) / 2, T_i = its whole channel duration (the parity of
        independent flips of probability p_gamma / 2; a flip does not depend on the bit's value, so the preparation
        time does not matter).
    The failure probability is accumulated directly (no 1 - (1 - p) cancellation)."""
    L = int(state)
    if channel == "exact":
        T = data_noise_durations(code, state, lam, noise_mode, rounds, after_preparation=True)
        p_one = np.exp(-T) if L == 1 else np.zeros(len(T))      # probability that each data bit reads 1
    elif channel == "pta":
        T = data_noise_durations(code, state, lam, noise_mode, rounds)
        flip = -np.expm1(-T) / 2
        p_one = 1 - flip if L == 1 else flip
    else:
        raise ValueError(channel)
    d = len(T)
    dist = _poisson_binomial(p_one)                            # dist[k] = P(k data bits read 1)
    if decoder == "any1":
        est1 = np.arange(d + 1) > 0
    elif decoder == "majority":
        est1 = np.arange(d + 1) > d // 2
    else:
        raise ValueError(decoder)
    return float(dist[est1].sum() if L == 0 else dist[~est1].sum())


def loglog_slope(lams, lers) -> float:
    x, y = np.log10(np.asarray(lams, float)), np.log10(np.asarray(lers, float))
    return float(np.polyfit(x, y, 1)[0])


def n_records(d: int, rounds: int = 3) -> int:
    return (1 << (d - 1)) ** rounds * (1 << d)


def pymatching_keys(s_list, x, d: int) -> np.ndarray:
    """Detection-event key (src/decoders/events.py layout) of records given as syndromes per round and data pattern:
    D_0 = s_0, D_r = s_r xor s_{r-1}, final F_k = x_k xor x_{k+1} xor s_{R-1,k}; bit (r * (d-1) + k)."""
    m = d - 1
    key = np.zeros_like(np.asarray(x), dtype=np.int64)
    prev = None
    for r, s in enumerate(s_list):
        ev = s if prev is None else (s ^ prev)
        key |= np.asarray(ev, dtype=np.int64) << (r * m)
        prev = s
    pairs = (x ^ (x >> 1)) & ((1 << m) - 1)
    key |= (pairs ^ prev).astype(np.int64) << (len(s_list) * m)
    return key


FAMILY_DECODERS = ("full_exact", "full_pta", "parity_exact", "parity_pta", "majority", "any1")


def exact_lers(d: int, lam: float, rounds: int = 3, **model_kw) -> dict[str, float]:
    """Exact logical error rates 'decoder|test_channel|state' of the uniform-prior decoders (FAMILY_DECODERS) by full
    enumeration; model_kw are passed to model_for (noise_mode, t2_over_t1, readout, excitation, depol2)."""
    code = f"bitflip_rep_d{d}"
    models = {(ch, h): model_for(code, str(h), lam, ch, rounds=rounds, **model_kw) for ch in ("exact", "pta") for h in (0, 1)}
    gens = {k: likelihood_chunks(m) for k, m in models.items()}
    out = {f"{n}|{ch}|{L}": 0.0 for n in FAMILY_DECODERS for ch in ("exact", "pta") for L in (0, 1)}
    S = 1 << (d - 1)
    for _ in range(S):
        lik = {k: next(g)[1] for k, g in gens.items()}
        dec = decisions_chunk(lik, d)
        for ch in ("exact", "pta"):
            for L in (0, 1):
                w = lik[(ch, L)]
                for n in FAMILY_DECODERS:
                    out[f"{n}|{ch}|{L}"] += float((w * failure_weight(dec[n], L)).sum())
    return out


# ------------------------------------------------------------------------------- Stage 5: pattern preparations
def complement_pattern(x) -> tuple[int, ...]:
    return tuple(1 - int(b) for b in x)


def domain_walls(x) -> int:
    return sum(int(x[i]) != int(x[i + 1]) for i in range(len(x) - 1))


def stabiliser_signs(x) -> int:
    """Noiseless syndrome of pattern x as an integer (bit k = x_k xor x_{k+1}): the decoders' reference."""
    return sum((int(x[k]) ^ int(x[k + 1])) << k for k in range(len(x) - 1))


def pattern_hypotheses(x) -> dict[int, str]:
    """{logical parity h: state string}: the two logical values of a pattern preparation are x and its complement
    (for odd d they have opposite parity)."""
    from .codes.repetition import pattern_state
    xs, xc = pattern_state(x), pattern_state(complement_pattern(x))
    L = sum(int(b) for b in x) % 2
    return {L: xs, 1 - L: xc}


def pymatching_flip_table(cc, lam: float, d: int, chunk: int = 1 << 20) -> np.ndarray:
    """Flip predicted by PyMatching on the PTA DEM of this circuit for every detection history (2^(4(d-1)) keys); the
    DEM describes detector flips relative to the noiseless circuit, so the keys must be relative to the stabiliser
    signs of the prepared pattern."""
    from .decoders import Features, reference_decoder
    dec = reference_decoder(cc, lam)
    n_det = 4 * (d - 1)
    out = np.empty(1 << n_det, dtype=np.uint8)
    for a in range(0, 1 << n_det, chunk):
        keys = np.arange(a, min(a + chunk, 1 << n_det), dtype=np.int64)
        ev = ((keys[:, None] >> np.arange(n_det)) & 1).astype(np.uint8)
        f = Features(ev, keys, np.zeros(len(keys), np.int64), np.zeros(len(keys), np.uint8), "test", [], n_det, "relevant")
        out[a:a + len(keys)] = dec.predict(f)[0]
    return out


def pattern_lers(d: int, lam: float, x, rounds: int = 3, pm_table: np.ndarray | None = None,
                 keep_decisions: bool = False) -> dict:
    """Exact logical error rates of the fixed decoders for the pattern preparation x (Stage 5), under the exact channel
    and the PTA, by full enumeration.
      parity_pta  parity-feature MAP with the PTA prior; hypotheses: the two logical values x and ~x, each with its own
                  circuit (for x = 0..0 / 1..1 this is the Stage 2 decoder parity_pta exactly). The MAP is invariant under
                  the fixed shift of the record by the known stabiliser signs, so it uses them as its reference.
      pymatching  (if pm_table is given: pymatching_flip_table of the PTA circuit of x) on detection events with the
                  first-round detectors taken relative to the known initial signs.
    Failure: estimate != parity(x) (ties count 1/2). Returns rates 'decoder|channel', the total probabilities and, with
    keep_decisions, the estimate of every record (record order) for each decoder."""
    if len(x) != d:
        raise ValueError("pattern length != d")
    code = f"bitflip_rep_d{d}"
    from .codes.repetition import pattern_state
    hyp = pattern_hypotheses(x)
    L = sum(int(b) for b in x) % 2
    models = {("pta", h): model_for(code, hyp[h], lam, "pta", rounds=rounds) for h in (0, 1)}
    models[("exact", L)] = model_for(code, pattern_state(x), lam, "exact", rounds=rounds)
    gens = {k: likelihood_chunks(m) for k, m in models.items()}
    S, X = 1 << (d - 1), 1 << d
    per_chunk = n_records(d, rounds) // S
    sig = stabiliser_signs(x)
    par = _parity(np.arange(X), d)
    out = {f"{n}|{ch}": 0.0 for n in ("parity_pta", "pymatching") for ch in ("exact", "pta")}
    total = {"exact": 0.0, "pta": 0.0}
    keep = {n: np.empty(n_records(d, rounds), dtype=np.uint8) for n in ("parity_pta", "pymatching")} if keep_decisions else None
    if pm_table is not None:
        grids = np.meshgrid(*([np.arange(S)] * (rounds - 1) + [np.arange(X)]), indexing="ij")
        xg = grids[-1]
    for s0 in range(S):
        lik = {}
        for k, g in gens.items():
            s0_, arr = next(g)
            assert s0_ == s0
            lik[k] = arr
        shape = lik[("pta", 0)].shape
        est = {"parity_pta": parity_decisions(lik[("pta", 0)].reshape(-1, X), lik[("pta", 1)].reshape(-1, X), d).reshape(shape)}
        if pm_table is not None:
            keys = pymatching_keys([np.full_like(xg, s0)] + list(grids[:-1]), xg, d) ^ sig     # first-round detectors vs signs
            est["pymatching"] = (par[xg] ^ pm_table[keys]).astype(np.uint8)
        for ch in ("exact", "pta"):
            w = lik[(ch, L)]
            total[ch] += float(w.sum())
            for n, e in est.items():
                out[f"{n}|{ch}"] += float((w * failure_weight(e, L)).sum())
        if keep is not None:
            for n, e in est.items():
                keep[n][s0 * per_chunk:(s0 + 1) * per_chunk] = e.ravel()
    if pm_table is None:
        out = {k: v for k, v in out.items() if not k.startswith("pymatching")}
        if keep is not None:
            del keep["pymatching"]
    res = {"ler": out, "total_probability": total, "L": L}
    if keep is not None:
        res["decisions"] = keep
    return res
