"""Interpretation notes shared by the E1 report and the diagnostics report (numbers are computed, never typed)."""
from __future__ import annotations

import math

FALLBACK_NOTE_THRESHOLD = 0.05


def fallback_caution(rows, code: str = "bitflip_rep_d7", threshold: float = FALLBACK_NOTE_THRESHOLD) -> list[str]:
    """rows: iterable of (code, state, lam, fallback_fraction_of_the_PTA_trained_table) on the exact test set.
    Returns markdown lines warning that D partly compares table vs matching when the largest fallback fraction of `code`
    is at least `threshold`; [] when there are no rows or the fallback is small."""
    mine = [r for r in rows if r[0] == code]
    if not mine:
        return []
    c, state, lam, frac = max(mine, key=lambda r: r[3])
    if frac < threshold:
        return []
    return [f"**Caution ({code}).** The PTA-trained table sends up to {100 * frac:.1f}% of the exact-test shots to its "
            f"fallback decoder (PyMatching on the PTA DEM; largest at |{state}⟩, λ = {lam:g}). The D values of this code "
            "therefore partly compare a lookup table with matching, not two tables only: interpret them with caution "
            "(source: results/processed/diagnostics.csv)."]


def chance_note(n_flagged: int, n_intervals: int) -> str:
    """The D < 0 flags (95% CI wholly below 0) against what chance alone would give over n computable D intervals."""
    if n_intervals == 0:
        return "No computable D intervals."
    expected = 0.025 * n_intervals                        # one-sided tail of a 95% interval, if the true D were 0 everywhere
    within = n_flagged <= expected + 2 * math.sqrt(expected)
    return (f"{n_flagged} of {n_intervals} computable D intervals {'has' if n_flagged == 1 else 'have'} D < 0 with the 95% CI wholly below 0. If the true D were "
            f"0 everywhere, about {expected:.1f} would be expected to do so by chance (2.5% per interval), so this is "
            + ("within chance and is not evidence of a real negative decoder effect." if within
               else "MORE than chance alone would give: investigate."))
