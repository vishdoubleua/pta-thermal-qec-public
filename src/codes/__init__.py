from __future__ import annotations

from .base import CodeCircuit, Stabilizer, memory_to_bits  # noqa: F401
from .repetition import bitflip_rep, phaseflip_rep
from .steane import steane


def build_code(name: str, state: str, rounds: int = 3, inject=(), inject_mid=()) -> CodeCircuit:
    """Build `name` (as in src.config.CODES) prepared in logical `state`."""
    if name == "steane":
        return steane(state, rounds, inject, inject_mid)
    for prefix, fn in (("bitflip_rep_d", bitflip_rep), ("phaseflip_rep_d", phaseflip_rep)):
        if name.startswith(prefix):
            return fn(int(name[len(prefix):]), state, rounds, inject, inject_mid)
    raise ValueError(f"unknown code {name!r}")
