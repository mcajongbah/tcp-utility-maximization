"""Per-run diagnostic figure (rates over time + bottleneck queue) and the shared figure style.
Cross-run figures for the report are in analysis.figures.

    python -m analysis.plots runs results/raw/e0_sanity --out results/figures/e0_sanity

Colour follows the entity. In a per-run figure the entity is the flow (categorical
slots in fixed order). In cross-run figures it is the algorithm (CC_COLORS), the same
in every chart. Palette: the validated dataviz reference instance (light mode).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.metrics import rate_grid, run_summary, flow_table  # noqa: E402
from analysis.parse import Run, iter_runs, load_run  # noqa: E402

SURFACE = "#fcfcfb"
TEXT, TEXT_2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e6e5e0"
WINDOW_FILL = "#f0efec"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CC_COLORS = {"reno": SLOTS[0], "cubic": SLOTS[1], "bbr": SLOTS[2]}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
})


def _flow_label(run: Run, i: int) -> str:
    f = run.cfg.flows[i]
    return f"flow {i}: {f.cc} {f.rtt_ms:g} ms"


def plot_run(run: Run, out: Path) -> Path:
    grid = rate_grid(run, bin_s=0.5)
    ft = flow_table(run)
    s = run_summary(run, ft)
    lo, hi = run.cfg.steady_window()
    n = run.cfg.n_flows
    by_cc = n > len(SLOTS)  # too many flows for distinct identities: colour by algorithm

    fig, (ax_r, ax_q) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    fig.subplots_adjust(top=0.86)
    for ax in (ax_r, ax_q):
        ax.axvspan(lo, hi, color=WINDOW_FILL, zorder=0, lw=0)

    for i in grid.columns:
        color = CC_COLORS[run.cfg.flows[i].cc] if by_cc else SLOTS[i]
        ax_r.plot(grid.index, grid[i], color=color, lw=2 if n <= 4 else 1, label=None if by_cc else _flow_label(run, i))
    if n <= 4:  # steady-state means as direct labels at the window's right edge, pushed apart
        ymax = max(float(grid.max().max()), 1.0) * 1.1
        ax_r.set_ylim(0, ymax)
        order = sorted(range(n), key=lambda k: ft.loc[k, "x_mbps"])
        ys, gap = [], 0.07 * ymax
        for k in order:
            y = ft.loc[k, "x_mbps"]
            ys.append(max(y, ys[-1] + gap) if ys else y)
        for k, y in zip(order, ys):
            ax_r.plot([hi, hi + 1.2], [ft.loc[k, "x_mbps"], y], color=SLOTS[k], lw=1)
            ax_r.annotate(f"{ft.loc[k, 'x_mbps']:.1f}", (hi + 1.4, y), va="center", color=TEXT_2, fontsize=8)
    if by_cc:
        for cc in dict.fromkeys(f.cc for f in run.cfg.flows):
            ax_r.plot([], [], color=CC_COLORS[cc], lw=2, label=cc)
    ax_r.set_ylabel("goodput (Mbps, 0.5 s bins)")
    if n > 4:
        ax_r.set_ylim(bottom=0)
    ax_r.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(n, 4) if not by_cc else 3,
                fontsize=8, borderaxespad=0.2)
    fig.text(0.125, 0.985, f"{run.cfg.exp} / {run.cfg.name} (rep {run.cfg.rep})",
             fontsize=10, fontweight="bold", color=TEXT, va="top")
    fig.text(0.125, 0.952, f"J = {s['jain']:.3f}    η = {s['eta']:.3f}    c_eff = {s['c_eff_mbps']:.1f} Mbps    "
                           f"drop rate = {s['q_drop_rate']:.1e}    grey band = steady-state window",
             fontsize=8, color=TEXT_2, va="top")

    q = run.qdisc
    if not q.empty:
        ax_q.plot(q["t"], q["backlog_pkts"], color=SLOTS[0], lw=1)
    ax_q.axhline(run.cfg.buffer_pkts, color=MUTED, lw=1, ls="--")
    ax_q.annotate(f"buffer B = {run.cfg.buffer_pkts} pkts", (0, run.cfg.buffer_pkts), xytext=(2, 3),
                  textcoords="offset points", color=TEXT_2, fontsize=8, va="bottom")
    ax_q.set_ylim(0, run.cfg.buffer_pkts * 1.15)
    ax_q.set_ylabel("bottleneck queue (pkts)")
    ax_q.set_xlabel("time since first flow start (s)")
    ax_q.set_xlim(left=-1, right=run.cfg.duration_s + 4)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("runs", help="one diagnostic PNG per completed run")
    p.add_argument("raw_root")
    p.add_argument("--out", default="results/figures")
    args = ap.parse_args(argv)
    for run_dir in iter_runs(args.raw_root):
        print(plot_run(load_run(run_dir), Path(args.out) / f"{run_dir.name}.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
