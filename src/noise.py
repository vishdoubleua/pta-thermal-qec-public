"""Single-qubit thermal-relaxation channels (zero temperature).

Formulas follow docs/conventions.md (Garner et al., arXiv:2512.09189): exact channel
(Kraus), PTA (Eq. 20), exact decomposition (Eq. 28-29) and reset
approximation (Eq. 30). Times tau, T1, T2 share any common unit.
"""
from __future__ import annotations

import math

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = {"I": I2, "X": X, "Y": Y, "Z": Z}


def validate(tau: float, T1: float, T2: float) -> None:
    if tau < 0 or T1 <= 0 or T2 <= 0:
        raise ValueError("need tau >= 0, T1 > 0, T2 > 0")
    if T2 > 2 * T1 * (1 + 1e-12):
        raise ValueError(f"T2={T2} > 2*T1={2 * T1} is unphysical")


def p_gamma_phi(tau: float, T1: float, T2: float) -> tuple[float, float]:
    validate(tau, T1, T2)
    p_gamma = -math.expm1(-tau / T1)
    # 1/T2 - 1/(2 T1) >= 0 by validation (clip tiny negative rounding)
    rate = max(1.0 / T2 - 0.5 / T1, 0.0)
    p_phi = -0.5 * math.expm1(-tau * rate)
    return p_gamma, p_phi


# ---------------------------------------------------------------- exact
def exact_kraus(tau: float, T1: float, T2: float) -> list[np.ndarray]:
    """dephasing(p_phi) o amplitude_damping(p_gamma) as a Kraus list."""
    pg, pp = p_gamma_phi(tau, T1, T2)
    E0 = np.array([[1, 0], [0, math.sqrt(1 - pg)]], dtype=complex)
    E1 = np.array([[0, math.sqrt(pg)], [0, 0]], dtype=complex)
    D0, D1 = math.sqrt(1 - pp) * I2, math.sqrt(pp) * Z
    return [D @ E for D in (D0, D1) for E in (E0, E1)]


# ------------------------------------------------------------------ PTA
def pta_probs(tau: float, T1: float, T2: float) -> dict[str, float]:
    """Eq. 20: p_x = p_y = p_gamma/4, p_z = 1/2 - p_gamma/4 - (1-2p_phi) sqrt(1-p_gamma)/2."""
    pg, pp = p_gamma_phi(tau, T1, T2)
    px = py = pg / 4
    pz = 0.5 - pg / 4 - (1 - 2 * pp) * math.sqrt(1 - pg) / 2
    return {"I": 1 - px - py - pz, "X": px, "Y": py, "Z": pz}


def pta_kraus(tau: float, T1: float, T2: float) -> list[np.ndarray]:
    return [math.sqrt(p) * PAULIS[k] for k, p in pta_probs(tau, T1, T2).items()]


def exact_kraus_compact(tau: float, T1: float, T2: float) -> list[np.ndarray]:
    """Same channel as exact_kraus with 3 Kraus operators instead of 4.

    Z E1 = E1 (E1 only has a |0><1| entry), so the two Kraus terms containing E1 are multiples of
    E1 and merge: {sqrt(1-p_phi) E0, sqrt(p_phi) Z E0, E1}. Valid for every T2 <= 2*T1; it is the
    form used for T2 > T1, where the Eq. 28-29 mixture has a negative weight.
    """
    pg, pp = p_gamma_phi(tau, T1, T2)
    E0 = np.array([[1, 0], [0, math.sqrt(1 - pg)]], dtype=complex)
    E1 = np.array([[0, math.sqrt(pg)], [0, 0]], dtype=complex)
    return [math.sqrt(1 - pp) * E0, math.sqrt(pp) * (Z @ E0), E1]


# ------------------------------------------- exact decomposition / reset
def decomposition_weights(tau: float, T1: float, T2: float) -> dict[str, float]:
    """Eq. 28-29: weights of I, Z, Reset|0>. (q_minus < 0 when T2 > T1.)"""
    validate(tau, T1, T2)
    a, b = math.exp(-tau / T1), math.exp(-tau / T2)
    pg, _ = p_gamma_phi(tau, T1, T2)
    return {"I": (a + b) / 2, "Z": (a - b) / 2, "Reset": pg}


def decomposition_is_valid_mixture(tau: float, T1: float, T2: float, tol: float = 1e-15) -> bool:
    return all(w >= -tol for w in decomposition_weights(tau, T1, T2).values())


def reset_kraus_ops() -> list[np.ndarray]:
    """Kraus ops of Reset|0>: |0><0| and |0><1|."""
    return [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]


def reset_approx_weights(tau: float, T1: float, T2: float) -> dict[str, float]:
    """Eq. 30: E_reset = q_plus I + (1 - q_plus) Reset|0>."""
    qp = decomposition_weights(tau, T1, T2)["I"]
    return {"I": qp, "Reset": 1 - qp}


def reset_approx_kraus(tau: float, T1: float, T2: float) -> list[np.ndarray]:
    w = reset_approx_weights(tau, T1, T2)
    return [math.sqrt(w["I"]) * I2] + [math.sqrt(w["Reset"]) * K for K in reset_kraus_ops()]


# -------------------------------------------------------------- helpers
def apply_kraus(kraus: list[np.ndarray], rho: np.ndarray) -> np.ndarray:
    return sum(K @ rho @ K.conj().T for K in kraus)


def kraus_trace_defect(kraus: list[np.ndarray]) -> float:
    """max |sum_k K^dag K - I| entry; ~0 for trace-preserving maps."""
    return float(np.abs(sum(K.conj().T @ K for K in kraus) - I2).max())


def pauli_twirl_probs(kraus: list[np.ndarray]) -> dict[str, float]:
    """Pauli twirl: p_P = sum_k |Tr(P K_k)/2|^2 (diagonal of the chi matrix)."""
    return {n: float(sum(abs(np.trace(P @ K) / 2) ** 2 for K in kraus)) for n, P in PAULIS.items()}
