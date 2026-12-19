"""E1 figures (E1 only): vector PDFs at IEEE single-column width (3.5 in), fonts >= 8 pt.

Data come from results/processed/E1_summary.csv (written by scripts/e1_report.py from the saved runs); nothing here is typed
by hand. Two figure types:

  ler_figure(df, code, state)  LER vs lambda: the two tables (colour: PTA-trained blue, exact-trained orange) on the two
                               test sets (exact: solid line, filled circle; PTA: dashed line, open square), Wilson 95%
                               intervals. A rate with zero failures cannot be drawn on a log axis: it is shown as a
                               downward triangle at its Wilson 95% upper bound.
  b_figure(df, code)           channel effect B = log10(p_PTA / p_exact) vs lambda, one line per state, 95% bootstrap CIs,
                               hollow markers where the config carries the low_count flag; for bit-flip |1> the scaling
                               estimate B_naive (not a fit) is drawn as a dashed horizontal line. States whose B is
                               undefined at every lambda (zero failures) are named in the legend as such.

Colour: categorical slots 1-3 of the reference palette in fixed order (blue, orange, aqua); identity is never colour
alone (line style and marker differ too).
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WIDTH_IN = 3.5
MIN_FONT_PT = 8
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")           # categorical slots 1-3, fixed order
GRID = "#d9d8d4"
INK = "#0b0b0b"
SECONDARY = "#52514e"
TABLE_COLOR = {"pta_table": COLORS[0], "exact_table": COLORS[1]}
TABLE_NAME = {"pta_table": "PTA-trained table", "exact_table": "exact-trained table"}
SET_STYLE = {"exact": dict(ls="-", marker="o", fill=True, name="exact noise"),
             "pta": dict(ls="--", marker="s", fill=False, name="PTA noise")}
STATE_LABEL = {"0": "$|0\\rangle$", "1": "$|1\\rangle$", "+": "$|+\\rangle$", "-": "$|-\\rangle$"}
PANEL_TITLE = {"bitflip_rep_d3": "bit-flip, d=3", "bitflip_rep_d5": "bit-flip, d=5", "bitflip_rep_d7": "bit-flip, d=7",
               "phaseflip_rep_d3": "phase-flip, d=3", "phaseflip_rep_d5": "phase-flip, d=5", "steane": "Steane [[7,1,3]]"}
CODE_TITLE = {"bitflip_rep_d3": "bit-flip repetition, d=3", "bitflip_rep_d5": "bit-flip repetition, d=5",
              "bitflip_rep_d7": "bit-flip repetition, d=7", "phaseflip_rep_d3": "phase-flip repetition, d=3",
              "phaseflip_rep_d5": "phase-flip repetition, d=5", "steane": "Steane [[7,1,3]]"}


def b_naive(code: str, state: str):
    """-log10(2)*(d+1)/2 for bit-flip |1> (scaling estimate, not a fit); None otherwise. Same as scripts/e1_report.py."""
    if state != "1" or not code.startswith("bitflip_rep_d"):
        return None
    return -math.log10(2) * (int(code.rsplit("d", 1)[1]) + 1) / 2


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"state": str})
    return df


def _style():
    plt.rcParams.update({"font.size": MIN_FONT_PT, "axes.labelsize": MIN_FONT_PT, "axes.titlesize": MIN_FONT_PT,
                         "xtick.labelsize": MIN_FONT_PT, "ytick.labelsize": MIN_FONT_PT, "legend.fontsize": MIN_FONT_PT,
                         "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "axes.edgecolor": SECONDARY, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
                         "axes.labelcolor": INK, "text.color": INK, "grid.color": GRID, "grid.linewidth": 0.5})


LAMBDA_GRID = (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3)
LAMBDA_LABEL = "$\\lambda=\\tau_{2q}/T_1$ ($\\times 10^{-3}$)"


def _lambda_axis(ax):
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator(LAMBDA_GRID))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{v * 1e3:g}" for v in LAMBDA_GRID]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(LAMBDA_GRID[0] * 0.8, LAMBDA_GRID[-1] * 1.25)
    ax.set_xlabel(LAMBDA_LABEL)


def _axes(fig_height, bottom):
    _style()
    fig = plt.figure(figsize=(WIDTH_IN, fig_height))
    ax = fig.add_axes([0.18, bottom, 0.78, 0.90 - bottom - 0.02])
    ax.grid(True, which="major", axis="both")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def ler_figure(df: pd.DataFrame, code: str, state: str):
    d = df[(df.code == code) & (df.state == state) & (df.kind == "rate") & (df.decoder.isin(TABLE_COLOR))]
    if d.empty:
        raise ValueError(f"no rate rows for {code} |{state}>")
    from matplotlib.lines import Line2D
    fig, ax = _axes(3.4, 0.36)
    offsets = {("pta_table", "exact"): -0.045, ("exact_table", "exact"): -0.015,
               ("pta_table", "pta"): 0.015, ("exact_table", "pta"): 0.045}          # log10 units, keeps CI bars apart
    zero_drawn = False
    for (table, ch), off in offsets.items():
        s = d[(d.decoder == table) & (d.set == ch)].sort_values("lam")
        st = SET_STYLE[ch]
        x = s.lam.to_numpy() * 10 ** off
        nz = s.failures.to_numpy() > 0
        color = TABLE_COLOR[table]
        if nz.any():
            y = s.estimate.to_numpy()[nz]
            err = np.vstack([y - s.ci_lo.to_numpy()[nz], s.ci_hi.to_numpy()[nz] - y])
            ax.errorbar(x[nz], y, yerr=err, color=color, ls=st["ls"], lw=1.0, marker=st["marker"], ms=3.6,
                        mfc=color if st["fill"] else "white", mec=color, mew=0.8, elinewidth=0.7, capsize=1.5,
                        label=f"{TABLE_NAME[table]}, {st['name']}")
        if (~nz).any():
            ax.plot(x[~nz], s.ci_hi.to_numpy()[~nz], ls="none", marker="v", ms=4.2, mfc="white", mec=color, mew=0.9,
                    label="no failures: Wilson upper bound" if not zero_drawn else None)
            zero_drawn = True
    ax.set_xscale("log")
    ax.set_yscale("log")
    _lambda_axis(ax)
    ax.set_ylabel("logical error rate")
    ax.set_title(f"{CODE_TITLE.get(code, code)}, {STATE_LABEL.get(state, state)}", color=INK)
    handles = [Line2D([], [], color=TABLE_COLOR["pta_table"], lw=1.4), Line2D([], [], color=TABLE_COLOR["exact_table"], lw=1.4),
               Line2D([], [], color=SECONDARY, ls="-", marker="o", ms=3.6, lw=1.0),
               Line2D([], [], color=SECONDARY, ls="--", marker="s", ms=3.6, mfc="white", lw=1.0)]
    labels = ["PTA-trained table", "exact-trained table", "exact noise", "PTA noise"]
    if zero_drawn:
        handles.append(Line2D([], [], ls="none", marker="v", ms=4.2, mfc="white", mec=SECONDARY))
        labels.append("0 failures: upper bound")
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, handlelength=2.0, columnspacing=1.2,
               labelspacing=0.3, bbox_to_anchor=(0.5, 0.0))
    return fig


def _draw_b(ax, df: pd.DataFrame, code: str, compact: bool = False):
    """B vs lambda of one code into `ax` (all states). compact: shorter legend labels for the multi-panel figure."""
    d = df[(df.code == code) & (df.kind == "B")]
    if d.empty:
        raise ValueError(f"no B rows for {code}")
    states = sorted(d.state.unique(), key=lambda s: ("0", "1", "+", "-").index(s))
    markers = ("o", "s", "D")
    lines = ("-", "--", "-.")
    open_ended = []
    for i, st in enumerate(states):
        s = d[(d.state == st) & d.estimate.notna()].sort_values("lam")
        color = COLORS[i % 3]
        if s.empty:
            ax.plot([], [], ls="none", label=f"{STATE_LABEL.get(st, st)}: undefined" + ("" if compact else " (0 failures)"))
            continue
        lo = s.estimate.to_numpy() - s.ci_lo.to_numpy()
        hi = s.ci_hi.to_numpy() - s.estimate.to_numpy()
        x = s.lam.to_numpy() * 10 ** ((i - (len(states) - 1) / 2) * 0.03)
        ax.plot(x, s.estimate, color=color, ls=lines[i % 3], lw=1.0, label=STATE_LABEL.get(st, st))
        for xi, yi, l, h, low in zip(x, s.estimate, lo, hi, s.low_count):
            if not (np.isfinite(l) and np.isfinite(h)):                   # open-ended CI (a zero count in a bootstrap
                open_ended.append((xi, yi, l, h, color))                  # replicate): drawn to the axis edge, see below
                ax.plot([xi], [yi], marker=markers[i % 3], ms=3.8, mfc="white" if low else color, mec=color, mew=0.8, ls="none")
                continue
            ax.errorbar([xi], [yi], yerr=[[l], [h]], color=color, marker=markers[i % 3], ms=3.8, elinewidth=0.7, capsize=1.5,
                        mfc="white" if low else color, mec=color, mew=0.8, ls="none")
        bn = b_naive(code, st)
        if bn is not None:
            ax.axhline(bn, color=color, ls=":", lw=1.0,
                       label="$B_{\\mathrm{naive}}$" if compact else "$B_{\\mathrm{naive}}$ (scaling est.)")
    ax.axhline(0.0, color=SECONDARY, lw=0.6)
    if open_ended:
        lo_edge, hi_edge = ax.get_ylim()
        for xi, yi, l, h, color in open_ended:
            for bound, edge, mk in ((l, lo_edge, "v"), (h, hi_edge, "^")):
                if not np.isfinite(bound):
                    ax.plot([xi, xi], [yi, edge], color=color, lw=0.7)
                    ax.plot([xi], [edge], marker=mk, ms=3.5, mfc=color, mec=color, ls="none")
                    break
        ax.set_ylim(lo_edge, hi_edge)
        ax.plot([], [], ls="none", marker="v", ms=3.5, mfc=SECONDARY, mec=SECONDARY, label="CI open-ended")
    ax.set_xscale("log")
    _lambda_axis(ax)
    ax.set_ylabel("$B$" if compact else "$B=\\log_{10}(p_{\\mathrm{PTA}}/p_{\\mathrm{exact}})$")
    ax.set_title(PANEL_TITLE.get(code, code) if compact else CODE_TITLE.get(code, code), color=INK)


def b_figure(df: pd.DataFrame, code: str):
    fig, ax = _axes(3.2, 0.34)
    _draw_b(ax, df, code)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, handlelength=2.0, columnspacing=1.2, labelspacing=0.3,
               bbox_to_anchor=(0.5, 0.0))
    return fig


def label_panels(axes) -> None:
    """Panel labels (a), (b), ... on the visible axes, in reading order: put in front of the panel title, or as a
    left-aligned title where a panel has none (journal version)."""
    for k, ax in enumerate([a for a in axes if a.get_visible()]):
        lab = f"({chr(ord('a') + k)})"
        title = ax.get_title()
        if title:
            ax.set_title(f"{lab} {title}")
        else:
            ax.set_title(lab, loc="left")


def b_all_figure(df: pd.DataFrame, panel_labels: bool = False):
    """B vs lambda for every code in one two-column-width figure (3 x 2 panels), legend inside each panel; with
    panel_labels, (a)-(f) in front of the panel titles (journal version)."""
    codes = [c for c in CODE_TITLE if ((df.code == c) & (df.kind == "B") & df.estimate.notna()).any()]
    if not codes:
        raise ValueError("no computable B in the table")
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.9), squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.94, bottom=0.12, wspace=0.34, hspace=0.50)
    for k, ax in enumerate(axes.ravel()):
        if k >= len(codes):
            ax.set_visible(False)
            continue
        ax.grid(True, which="major", axis="both")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        _draw_b(ax, df, codes[k], compact=True)
        if k % 3:
            ax.set_ylabel("")
        h, lab = ax.get_legend_handles_labels()
        ax.legend(h, lab, loc="best", frameon=False, handlelength=1.6, labelspacing=0.2, borderaxespad=0.2)
    if panel_labels:
        label_panels(axes.ravel())
    return fig


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path


def figure_jobs(df: pd.DataFrame):
    """(file name, builder) for every E1 figure: LER vs lambda per code/state, B vs lambda per code."""
    jobs = []
    for code, state in sorted({(c, s) for c, s in zip(df.code, df.state)}):
        jobs.append((f"E1_ler_{code}_{'plus' if state == '+' else 'minus' if state == '-' else state}.pdf",
                     lambda c=code, s=state: ler_figure(df, c, s)))
    for code in sorted(df.code.unique()):
        if (df[(df.code == code) & (df.kind == "B")].estimate.notna()).any():
            jobs.append((f"E1_B_{code}.pdf", lambda c=code: b_figure(df, c)))
    jobs.append(("E1_B_all.pdf", lambda: b_all_figure(df)))        # two-column figure of the paper
    return jobs


def make_e1_figures(csv_path, out_dir: Path) -> list[Path]:
    df = load(csv_path)
    return [save(build(), out_dir / name) for name, build in figure_jobs(df)]
