"""Timing model (Garner et al. ratio): lambda = tau_2q / T1.

tau_1q = 0.5*lambda, tau_2q = lambda, tau_meas = 10*lambda, in units of T1.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import noise

RATIO_1Q = 0.5
RATIO_2Q = 1.0
RATIO_MEAS = 10.0


@dataclass(frozen=True)
class Durations:
    """Gate/measurement durations in units of T1."""
    tau_1q: float
    tau_2q: float
    tau_meas: float

    def of(self, kind: str) -> float:
        try:
            return {"1q": self.tau_1q, "2q": self.tau_2q, "meas": self.tau_meas}[kind]
        except KeyError:
            raise ValueError(f"unknown layer kind {kind!r}") from None


def durations(lam: float) -> Durations:
    if not lam > 0:
        raise ValueError(f"lambda must be > 0, got {lam!r}")
    return Durations(RATIO_1Q * lam, RATIO_2Q * lam, RATIO_MEAS * lam)


def p_gamma(lam: float, kind: str) -> float:
    """Amplitude-damping probability for one layer of the given kind (T1 = 1)."""
    return noise.p_gamma_phi(durations(lam).of(kind), 1.0, 1.0)[0]
