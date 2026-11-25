"""Brute-force exact outcome distribution of a scheduled circuit (small codes only).

Independent of Aer: a numpy density-matrix evolution that follows the circuit's own instruction
sequence, branching on every measurement. Channels are rebuilt from src.noise (analytic Kraus
operators) using the duration encoded in each noise label, so it is ground truth for whichever
Aer representation (Kraus / mixture) the circuit happens to carry. Cost: 2^(#measurements) leaves
x a 2^n x 2^n matrix -- fine for bitflip_rep_d3 (5 qubits, 9 measurements), not for Steane.
"""
from __future__ import annotations

import numpy as np

from src import noise

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_GATES = {"h": _H, "x": noise.X, "y": noise.Y, "z": noise.Z}
_CX = np.zeros((4, 4), dtype=complex)           # basis order (control, target)
for c in (0, 1):
    for t in (0, 1):
        _CX[2 * c + (t ^ c), 2 * c + t] = 1
_P0 = np.array([[1, 0], [0, 0]], dtype=complex)
_P1 = np.array([[0, 0], [0, 1]], dtype=complex)
_RESET = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]


def _apply(rho, op, qubits, n):
    """rho -> op rho op^dagger for `op` acting on `qubits` (big-endian within the op)."""
    k = len(qubits)
    o = op.reshape((2,) * (2 * k))
    rho = np.moveaxis(np.tensordot(o, rho, axes=(list(range(k, 2 * k)), list(qubits))), list(range(k)), list(qubits))
    oc = o.conj()
    rho = np.moveaxis(np.tensordot(rho, oc, axes=([n + q for q in qubits], list(range(k, 2 * k)))),
                      list(range(-k, 0)), [n + q for q in qubits])
    return rho


def _channel(rho, kraus, q, n):
    return sum(_apply(rho, K, (q,), n) for K in kraus)


def exact_distribution(circuit, channel: str | None, t2_over_t1: float = 1.0) -> np.ndarray:
    """P(classical register = b) for b = 0 .. 2^n_clbits - 1 (clbit i = bit i of b)."""
    n, ncl = circuit.num_qubits, circuit.num_clbits
    kr = {"exact": noise.exact_kraus, "pta": noise.pta_kraus, "reset": noise.reset_approx_kraus}
    ops = []
    for inst in circuit.data:
        name = inst.operation.name
        qs = tuple(circuit.find_bit(q).index for q in inst.qubits)
        if name == "barrier":
            continue
        if name in ("quantum_channel", "qerror_loc"):
            tau = float(inst.operation.label.split("|")[4])
            ops.append(("chan", qs[0], kr[channel](tau, 1.0, t2_over_t1)))
        elif name in _GATES:
            ops.append(("gate", qs, _GATES[name]))
        elif name == "cx":
            ops.append(("gate", qs, _CX))
        elif name == "measure":
            ops.append(("meas", qs[0], circuit.find_bit(inst.clbits[0]).index))
        elif name == "reset":
            ops.append(("chan", qs[0], _RESET))
        else:
            raise ValueError(name)
    dist = np.zeros(2 ** ncl)
    rho0 = np.zeros((2,) * (2 * n), dtype=complex)
    rho0[(0,) * (2 * n)] = 1.0

    def run(i, rho, bits):
        while i < len(ops):
            kind = ops[i][0]
            if kind == "gate":
                rho = _apply(rho, ops[i][2], ops[i][1], n)
            elif kind == "chan":
                rho = _channel(rho, ops[i][2], ops[i][1], n)
            else:
                q, cb = ops[i][1], ops[i][2]
                for outcome, P in ((0, _P0), (1, _P1)):
                    r = _apply(rho, P, (q,), n)
                    run(i + 1, r, bits | (outcome << cb))
                return
            i += 1
        dist[bits] += np.trace(rho.reshape(2 ** n, 2 ** n)).real

    run(0, rho0, 0)
    return dist


# =====================================================================================
# Deterministic non-selective density-matrix reference (scales to the 13-qubit Steane circuit)
# =====================================================================================
import hashlib  # noqa: E402
from pathlib import Path  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parent / ".exact_dm_cache"


def _blocks(kraus):
    """Single-qubit channel as two 2x2 blocks of its superoperator: populations (rho00, rho11) and
    coherences (rho01, rho10). Holds for every channel used here (exact, PTA, reset) because they
    commute with Z-dephasing symmetry; verified numerically."""
    S = sum(np.kron(K, K.conj()) for K in kraus)               # S[(i,j),(k,l)] = sum K_ik conj(K_jl)
    pop, coh = S[np.ix_([0, 3], [0, 3])], S[np.ix_([1, 2], [1, 2])]
    rest = S.copy()
    rest[np.ix_([0, 3], [0, 3])] = 0
    rest[np.ix_([1, 2], [1, 2])] = 0
    assert np.abs(rest).max() < 1e-12, "channel mixes populations and coherences"
    assert np.abs(pop.imag).max() < 1e-12 and np.abs(coh.imag).max() < 1e-12
    return pop.real, coh.real


class _DM:
    """n-qubit density matrix stored flat (qubit 0 = most significant bit of row and column index);
    every operation updates it in place through strided views, with at most a half-size temporary."""

    def __init__(self, n, real):
        self.n = n
        self.rho = np.zeros((1 << n, 1 << n), dtype=np.float64 if real else np.complex128)
        self.rho[0, 0] = 1.0
        self.flat = self.rho.reshape(-1)

    def _v6(self, q):
        n = self.n
        return self.flat.reshape(1 << q, 2, 1 << (n - 1 - q), 1 << q, 2, 1 << (n - 1 - q))

    def _quarters(self, q):
        V = self._v6(q)
        return V[:, 0, :, :, 0, :], V[:, 1, :, :, 1, :], V[:, 0, :, :, 1, :], V[:, 1, :, :, 0, :]

    def channel(self, q, pop, coh):
        v00, v11, v01, v10 = self._quarters(q)
        (a, b), (c, d) = pop
        (e, f), (g, h) = coh
        t = a * v00
        t += b * v11
        v11 *= d
        v11 += c * v00
        v00[...] = t
        t = e * v01
        t += f * v10
        v10 *= h
        v10 += g * v01
        v01[...] = t

    def unitary(self, q, U):
        V = self._v6(q)
        for axis, M in ((1, U), (4, U.conj())):                 # rho -> U rho U^dagger
            sl = [slice(None)] * 6
            sl[axis] = 0
            R0 = V[tuple(sl)]
            sl[axis] = 1
            R1 = V[tuple(sl)]
            t = M[0, 0] * R0
            t += M[0, 1] * R1
            R1 *= M[1, 1]
            R1 += M[1, 0] * R0
            R0[...] = t

    def cx(self, c, t):
        r = self.rho.reshape((2,) * (2 * self.n))
        for off in (0, self.n):
            idx = [slice(None)] * (2 * self.n)
            idx[off + c], idx[off + t] = 1, 0
            A = r[tuple(idx)]
            idx[off + t] = 1
            B = r[tuple(idx)]
            tmp = A.copy()
            A[...] = B
            B[...] = tmp

    def dephase(self, q):
        _, _, v01, v10 = self._quarters(q)
        v01[...] = 0
        v10[...] = 0

    def reset(self, q):
        v00, v11, v01, v10 = self._quarters(q)
        v00 += v11
        v11[...] = 0
        v01[...] = 0
        v10[...] = 0

    def diagonal(self):
        return np.diagonal(self.rho).real.copy()


def exact_final_diagonal(circuit, channel, t2_over_t1):
    """Exact Z-basis diagonal (length 2^n, qubit 0 = most significant bit) of the final state.

    Mid-circuit measurements are non-selective (outcomes are never fed forward, so they cannot
    change the joint statistics of the remaining qubits): measure+reset replaces the qubit by |0>, a
    bare mid-circuit measure dephases it in Z, and a final measure dephases it (retired qubits: nothing
    acts on them afterwards, so their diagonal is exactly their measured-outcome distribution and is
    jointly valid with every other qubit's). Evolution is deterministic and in place.
    """
    n = circuit.num_qubits
    kr = {"exact": noise.exact_kraus, "pta": noise.pta_kraus, "reset": noise.reset_approx_kraus}
    ops = []
    for inst in circuit.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        qs = tuple(circuit.find_bit(q).index for q in inst.qubits)
        ops.append((name, qs, inst.operation))
    per_qubit = {q: [i for i, (_, qs, _) in enumerate(ops) if q in qs] for q in range(n)}
    real = all(name != "y" for name, _, _ in ops)
    dm = _DM(n, real)
    cache = {}
    for i, (name, qs, op) in enumerate(ops):
        if name in ("quantum_channel", "qerror_loc"):
            tau = float(op.label.split("|")[4])
            if tau not in cache:
                cache[tau] = _blocks(kr[channel](tau, 1.0, t2_over_t1))
            dm.channel(qs[0], *cache[tau])
        elif name in _GATES:
            U = _GATES[name]
            dm.unitary(qs[0], U.real if real else U)
        elif name == "cx":
            dm.cx(*qs)
        elif name == "measure":
            later = [j for j in per_qubit[qs[0]] if j > i]
            if not later or ops[later[0]][0] != "reset":
                dm.dephase(qs[0])                    # final or bare measure (a following reset subsumes it)
        elif name == "reset":
            dm.reset(qs[0])
        else:
            raise ValueError(name)
    diag = dm.diagonal()
    assert abs(diag.sum() - 1) < 1e-8, diag.sum()
    return diag


def marginal_from_diagonal(diag, n, readout_qubits):
    """Distribution of `readout_qubits` (k qubits -> 2^k outcomes, index = sum_i bit_i << i with bit_i the
    outcome on readout_qubits[i]) from the full n-qubit diagonal."""
    k = len(readout_qubits)
    t = np.asarray(diag).reshape((2,) * n)
    others = tuple(q for q in range(n) if q not in readout_qubits)
    t = t.sum(axis=others) if others else t
    order = sorted(readout_qubits)                              # axes of t, ascending qubit
    out = np.zeros(1 << k)
    for flat_idx, p in enumerate(t.reshape(-1)):
        bits = [(flat_idx >> (k - 1 - a)) & 1 for a in range(k)]        # bits[a] belongs to order[a]
        out[sum(bits[order.index(q)] << i for i, q in enumerate(readout_qubits))] += p
    return out


def exact_readout_distribution(circuit, channel, t2_over_t1, readout_qubits):
    return marginal_from_diagonal(exact_final_diagonal(circuit, channel, t2_over_t1), circuit.num_qubits,
                                  readout_qubits)


def _fingerprint(circuit, channel, t2, extra=()):
    h = hashlib.sha256()
    for inst in circuit.data:
        h.update(repr((inst.operation.name, [circuit.find_bit(q).index for q in inst.qubits],
                       getattr(inst.operation, "label", None))).encode())
    h.update(repr((channel, t2, list(extra))).encode())
    for f in (Path(__file__), Path(noise.__file__)):         # stale caches die when the reference changes
        h.update(f.read_bytes())
    return h.hexdigest()[:20]


def cached_final_diagonal(circuit, channel, t2_over_t1):
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"diag_{_fingerprint(circuit, channel, t2_over_t1)}.npy"
    if path.exists():
        return np.load(path)
    diag = exact_final_diagonal(circuit, channel, t2_over_t1)
    np.save(path, diag)
    return diag


def cached_readout_distribution(circuit, channel, t2_over_t1, readout_qubits):
    return marginal_from_diagonal(cached_final_diagonal(circuit, channel, t2_over_t1),
                                  circuit.num_qubits, readout_qubits)
