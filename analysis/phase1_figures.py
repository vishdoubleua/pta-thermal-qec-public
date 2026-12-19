"""Figures of the Phase 1 revision (vector PDF, IEEE column width 3.5 in or text width 7.16 in, fonts >= 8 pt), from
results/processed only. Called by scripts/make_all.py.

  stage2_ler.pdf          F3  exact logical error rate of the full-record MAP decoders vs lambda (bit-flip |1_L>,
                              d = 3, 5, 7): exact-prior decoder on exact noise and PTA-prior decoder on PTA noise, with
                              the fitted log-log slopes (stage2_summary.json)
  e6_families.pdf         F4  end-to-end B + D of the full-record and parity-feature MAP families vs the added mechanism
                              strength (readout r, excitation n, two-qubit depolarising q), lambda = 4e-3, |1_L>
                              (E6_effects.csv)
  e7_t2t1.pdf             F5  phase-flip B vs T2/T1 (E7_results.csv; T2/T1 = 1 = E1), 95% intervals, hollow = < 30
                              failures in a rate
  stage5_pred_vs_exact.pdf F6  predicted vs exact B on the pattern preparations (stage5_patterns.csv)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import e1_figures as ef  # noqa: E402

PROC = ROOT / "results" / "processed"
TEXT_WIDTH_IN = 7.16
D_COLOR = {3: ef.COLORS[0], 5: ef.COLORS[1], 7: ef.COLORS[2]}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ef._style()
    return plt


def fig_stage2_ler(out: Path) -> Path:
    plt = _plt()
    s = json.loads((PROC / "stage2_summary.json").read_text())["P1"]["slopes"]
    fig, ax = plt.subplots(figsize=(ef.WIDTH_IN, 3.3))
    for d in (3, 5, 7):
        for key, ls, mk, fill, lab in (("exact_map_exact_noise", "-", "o", True, "exact"), ("pta_map_pta_noise", "--", "s", False, "PTA")):
            e = s[f"{key}|d{d}"]
            x, y = np.array(e["points"]).T
            c = D_COLOR[d]
            ax.loglog(x, y, ls=ls, color=c, lw=1.0, marker=mk, ms=3.4, mfc=c if fill else "white", mec=c, mew=0.8)
    ax.set_xlabel(r"$\lambda = \tau_{2q}/T_1$")
    ax.set_ylabel("logical error rate (exact)")
    ax.set_xlim(2.0e-4, 1.0e-2)
    ax.grid(True, which="major")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=D_COLOR[d], lw=1.4) for d in (3, 5, 7)]
    h += [Line2D([], [], color=ef.SECONDARY, ls="-", marker="o", ms=3.4, lw=1.0),
          Line2D([], [], color=ef.SECONDARY, ls="--", marker="s", ms=3.4, mfc="white", lw=1.0)]
    labs = [f"d = {d}: slopes {s[f'exact_map_exact_noise|d{d}']['slope']:.2f} / {s[f'pta_map_pta_noise|d{d}']['slope']:.2f}"
            for d in (3, 5, 7)] + ["exact noise, exact MAP", "PTA noise, PTA MAP"]
    fig.legend(h, labs, loc="lower center", ncol=2, frameon=False, fontsize=8, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    return ef.save(fig, out)


MECH = (("readout", "readout error $r$"), ("excitation", "excited-state fraction $n$"), ("depol2", "2q depolarising $q$"))


def fig_e6_families(out: Path, lam: float = 4e-3, state: str = "1", panel_labels: bool = False) -> Path:
    plt = _plt()
    e = pd.read_csv(PROC / "E6_effects.csv", dtype={"state": str})
    e = e[np.isclose(e.lam, lam) & (e.state == state)]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.5), sharey=True)
    for ax, (mech, label) in zip(axes, MECH):
        g = e[e.mechanism == mech]
        vals = sorted(g.value.unique())
        pos = {v: i for i, v in enumerate(vals)}
        for d in (3, 5, 7):
            for fam, ls, mk, fill in (("full", "-", "o", True), ("parity", "--", "s", False)):
                s = g[(g.d == d) & (g.family == fam)].sort_values("value")
                c = D_COLOR[d]
                ax.plot([pos[v] for v in s.value], s.B_plus_D, ls=ls, color=c, lw=1.0, marker=mk, ms=3.4,
                        mfc=c if fill else "white", mec=c, mew=0.8)
        ax.axhline(0.0, color=ef.SECONDARY, lw=0.6)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(["0"] + [f"$10^{{{int(round(math.log10(v)))}}}$" if abs(math.log10(v) - round(math.log10(v))) < 1e-9
                                    else f"{v:g}" for v in vals[1:]])
        ax.set_xlabel(label)
        ax.grid(True)
    axes[0].set_ylabel("end-to-end bias $B + D$")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=D_COLOR[d], lw=1.4) for d in (3, 5, 7)]
    h += [Line2D([], [], color=ef.SECONDARY, ls="-", marker="o", ms=3.4, lw=1.0),
          Line2D([], [], color=ef.SECONDARY, ls="--", marker="s", ms=3.4, mfc="white", lw=1.0)]
    axes[-1].legend(h, ["d = 3", "d = 5", "d = 7", "full record", "parity features"], loc="upper right", frameon=False,
                    fontsize=8, handlelength=1.8)
    if panel_labels:
        ef.label_panels(axes)
    fig.tight_layout()
    return ef.save(fig, out)


def fig_e7(out: Path, panel_labels: bool = False) -> Path:
    plt = _plt()
    e = pd.read_csv(PROC / "E7_results.csv", dtype={"state": str})
    fig, axes = plt.subplots(1, 2, figsize=(ef.WIDTH_IN, 2.8), sharey=True)
    style = {("+", 1e-3): (ef.COLORS[0], "-", "o"), ("+", 4e-3): (ef.COLORS[0], "--", "s"),
             ("-", 1e-3): (ef.COLORS[1], "-", "o"), ("-", 4e-3): (ef.COLORS[1], "--", "s")}
    for ax, code in zip(axes, ("phaseflip_rep_d3", "phaseflip_rep_d5")):
        for (st, lam), (c, ls, mk) in style.items():
            s = e[(e.code == code) & (e.state == st) & np.isclose(e.lam, lam)].sort_values("t2_over_t1")
            off = {(  "+", 1e-3): -0.045, ("+", 4e-3): -0.015, ("-", 1e-3): 0.015, ("-", 4e-3): 0.045}[(st, lam)]
            x = s.t2_over_t1.to_numpy() + off
            y = s.B.to_numpy(dtype=float)
            ok = ~np.isnan(y)
            ax.plot(x[ok], y[ok], ls=ls, color=c, lw=0.9)
            for xi, yi, ci, low in zip(x[ok], y[ok], s.B_ci[ok], s.B_low_count[ok]):
                lo, hi = json.loads(ci) if isinstance(ci, str) else (np.nan, np.nan)
                lo = yi - 1.0 if not np.isfinite(lo) else lo
                hi = yi + 1.0 if not np.isfinite(hi) else hi
                ax.errorbar([xi], [yi], yerr=[[yi - lo], [hi - yi]], color=c, marker=mk, ms=3.2, elinewidth=0.6, capsize=1.2,
                            mfc="white" if low else c, mec=c, mew=0.8, ls="none")
        ax.axhline(0.0, color=ef.SECONDARY, lw=0.6)
        ax.set_title(ef.PANEL_TITLE.get(code, code), fontsize=8)
        ax.set_xlabel("$T_2/T_1$")
        ax.set_xticks([0.5, 1.0, 1.5, 2.0])
        ax.set_ylim(-1.0, 1.2)
        ax.grid(True)
    axes[0].set_ylabel("channel effect $B$")
    if panel_labels:
        ef.label_panels(axes)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, ls=ls, marker=mk, ms=3.2, lw=0.9) for (c, ls, mk) in style.values()]
    labs = [r"$|+\rangle$, $10^{-3}$", r"$|+\rangle$, $4{\times}10^{-3}$", r"$|-\rangle$, $10^{-3}$", r"$|-\rangle$, $4{\times}10^{-3}$"]
    fig.legend(h, labs, loc="lower center", ncol=4, frameon=False, fontsize=8, handlelength=1.4, columnspacing=0.6,
               handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return ef.save(fig, out)


def fig_stage5(out: Path) -> Path:
    plt = _plt()
    from matplotlib.lines import Line2D
    df = pd.read_csv(PROC / "stage5_patterns.csv")
    dec = "parity_pta"
    el = df[(df[f"{dec}_p_exact"] > 0) & (df[f"{dec}_p_exact"] < 0.1) & np.isfinite(df[f"{dec}_B"])]
    fig, ax = plt.subplots(figsize=(ef.WIDTH_IN, 3.0))
    vals = list(el[f"{dec}_B"]) + [v for v in el[f"{dec}_level1_B"] if math.isfinite(v)] + [v for v in el.level0_B if math.isfinite(v)]
    lo, hi = min(vals) - 0.2, max(vals) + 0.2
    xs = np.linspace(lo, hi, 200)
    band = np.maximum(0.1, 0.2 * np.abs(xs))
    ax.fill_between(xs, xs - band, xs + band, color=ef.GRID, alpha=0.7, lw=0)
    ax.plot(xs, xs, color=ef.SECONDARY, lw=0.7)
    for d in (3, 5, 7):
        g = el[el.d == d]
        c = D_COLOR[d]
        f1 = np.isfinite(g[f"{dec}_level1_B"])
        ax.plot(g[f"{dec}_B"][f1], g[f"{dec}_level1_B"][f1], ls="none", marker="o", ms=3.4, mfc=c, mec="white", mew=0.4)
        f0 = np.isfinite(g.level0_B)
        ax.plot(g[f"{dec}_B"][f0], g.level0_B[f0], ls="none", marker="s", ms=3.4, mfc="white", mec=c, mew=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("exact $B$ (enumeration)")
    ax.set_ylabel("predicted $B$")
    ax.grid(True)
    h = [Line2D([], [], ls="none", marker="o", ms=4, mfc=D_COLOR[d], mec=D_COLOR[d]) for d in (3, 5, 7)]
    h += [Line2D([], [], ls="none", marker="o", ms=4, mfc=ef.SECONDARY, mec=ef.SECONDARY),
          Line2D([], [], ls="none", marker="s", ms=4, mfc="white", mec=ef.SECONDARY)]
    ax.legend(h, ["d = 3", "d = 5", "d = 7", "level 1", "level 0"], loc="upper left", frameon=False, ncol=2, fontsize=8,
              handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout()
    return ef.save(fig, out)


def make_phase1_figures(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [fig_stage2_ler(out_dir / "stage2_ler.pdf"), fig_e6_families(out_dir / "e6_families.pdf"),
            fig_e7(out_dir / "e7_t2t1.pdf"), fig_stage5(out_dir / "stage5_pred_vs_exact.pdf")]


def make_journal_figures(out_dir: Path, e1_csv: Path) -> list[Path]:
    """The multi-panel figures with panel labels (a), (b), ... for the journal version; the conference versions keep
    the unlabelled files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return [ef.save(ef.b_all_figure(ef.load(e1_csv), panel_labels=True), out_dir / "E1_B_all_panels.pdf"),
            fig_e6_families(out_dir / "e6_families_panels.pdf", panel_labels=True),
            fig_e7(out_dir / "e7_t2t1_panels.pdf", panel_labels=True)]


if __name__ == "__main__":
    for p in make_phase1_figures(ROOT / "figures"):
        print(p)
