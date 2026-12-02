"""Compact figures for the 3-page report (report/report.tex): 7-inch wide, no in-figure titles
(the captions carry them), same colours and data as analysis.figures.

    python -m analysis.figures_short [--processed results/processed] [--out results/figures/short]

    short_results  (a) winner's share in mixed pairs vs buffer, (b) RTT fairness at 1 BDP,
                   (c) median queueing delay vs buffer
    short_fits     (a) price response of all three algorithms, (b) NUM prediction for mixed pairs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

from analysis.figures import (CC_LABEL, CCS, E2_BUFFERS, MIXED, PCT, PRIMARY_PRICE, PRIMARY_RTT, WIRE_BYTES,
                              direct_labels, explode_shares, load_runs, pairing, pct_range)
from analysis.fit import load_processed, same_algorithm
from analysis.plots import CC_COLORS, MUTED, SURFACE, TEXT, TEXT_2, plt
from analysis.qa import MIN_LOSS_EPISODES
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

WIDTH_IN = 7.0                      # \textwidth of the 3-page report (letter, 0.75 in margins)
STYLE = {"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titleweight": "bold",
         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}
LABEL_FS = 7
NUM = FuncFormatter(lambda v, _: f"{v:g}")


def _save(fig, out: Path, stem: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out / f"{stem}.pdf"


def _marker(ax, x, y, color, hollow, marker="o", ms=4.5):
    ax.plot([x], [y], ls="none", marker=marker, ms=ms, mec=color, mew=1.2,
            mfc="white" if hollow else color, zorder=4)


# ---------------------------------------------------------------- results: pairs, RTT, queue

def short_results(flows: pd.DataFrame, runs: pd.DataFrame, out: Path) -> Path:
    fig, (ax_p, ax_r, ax_q) = plt.subplots(1, 3, figsize=(WIDTH_IN, 1.9),
                                           gridspec_kw={"width_ratios": [1, 1, 1], "wspace": 0.62})
    xs = np.arange(len(E2_BUFFERS))
    r = runs.set_index("run_id")

    # (a) mixed pairs: share of the second-named algorithm (the one that wins somewhere)
    f2 = flows[flows["exp"] == "e2_pairings"].assign(pair=lambda d: d["name"].map(pairing))
    handles = []
    for pair, style, marker in (("cubic-vs-bbr", "-", "o"), ("reno-vs-bbr", "--", "s"), ("reno-vs-cubic", "-", "o")):
        a, b = pair.split("-vs-")
        g = f2[(f2["pair"] == pair) & (f2["flow"] == 1)].join(r["no_eq"], on="run_id")
        agg = g.groupby("buffer_bdp").agg(s=("share", "mean"), lo=("share", "min"), hi=("share", "max"),
                                          no_eq=("no_eq", "mean")).reindex(E2_BUFFERS)
        c = CC_COLORS[b]
        ax_p.vlines(xs, agg["lo"], agg["hi"], color=c, lw=0.8)
        ax_p.plot(xs, agg["s"], color=c, lw=1.6, ls=style)
        for x, y, h in zip(xs, agg["s"], agg["no_eq"] > 0.5):
            _marker(ax_p, x, y, c, h, marker)
        handles.append(Line2D([], [], color=c, lw=1.6, ls=style, marker=marker, ms=4,
                              label=f"{CC_LABEL[b]} vs {CC_LABEL[a]}"))
    ax_p.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax_p.set_xticks(xs, [f"{b:g}" for b in E2_BUFFERS])
    ax_p.set_xlim(-0.3, len(xs) - 0.7)
    ax_p.set_ylim(0, 1)
    ax_p.yaxis.set_major_formatter(PCT)
    ax_p.set_xlabel("buffer (BDP)")
    ax_p.set_ylabel("share of the first-named")
    ax_p.set_title("(a) Mixed pairs", loc="left")
    ax_p.legend(handles=handles, loc="lower left", frameon=False, fontsize=6.5, handlelength=2.2,
                borderaxespad=0.3, labelspacing=0.3)
    ax_p.grid(axis="x", visible=False)

    # (b) RTT fairness at 1 BDP: share of the longer-RTT flow
    f1 = flows[(flows["exp"] == "e1_rtt") & (flows["n_flows"] == 2) & (flows["buffer_bdp"] == 1) & (flows["flow"] == 1)]
    rtts = np.array(sorted(f1["rtt_ms"].unique()))
    ends = []
    for cc in CCS:
        g = f1[f1["cc"] == cc].groupby("rtt_ms")["share"].agg(["mean", "min", "max"])
        c = CC_COLORS[cc]
        ax_r.vlines(g.index, g["min"], g["max"], color=c, lw=0.8)
        ax_r.plot(g.index, g["mean"], color=c, lw=1.6, marker="o", ms=4, mec=c, mfc=c)
        ends.append((float(g["mean"].iloc[-1]), CC_LABEL[cc]))
    ax_r.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax_r.set_xscale("log")
    ax_r.set_xlim(8.5, 230)
    ax_r.xaxis.set_major_locator(FixedLocator(rtts))
    ax_r.xaxis.set_major_formatter(NUM)
    ax_r.xaxis.set_minor_locator(NullLocator())
    ax_r.set_ylim(0, 1)
    ax_r.yaxis.set_major_formatter(PCT)
    ax_r.set_xlabel("RTT of flow B (ms); flow A: 10 ms")
    ax_r.set_ylabel("flow B's share")
    ax_r.set_title("(b) RTT fairness, 1 BDP", loc="left")
    direct_labels(ax_r, rtts[-1], ends, min_gap=0.11, dx=4, fontsize=LABEL_FS)

    # (c) median queueing delay, two flows of one algorithm
    e2 = runs[runs["exp"] == "e2_pairings"].assign(pair=lambda d: d["name"].map(pairing))
    ms_per_pkt = WIRE_BYTES * 8 / (e2["bw_mbps"].iat[0] * 1e6) * 1e3
    full = [int(e2[e2["buffer_bdp"] == b]["buffer_pkts"].iat[0]) * ms_per_pkt for b in E2_BUFFERS]
    ax_q.plot(xs, full, color=MUTED, lw=1, ls=":")
    ax_q.axhline(50, color=MUTED, lw=0.6, ls=(0, (1, 3)))
    ends = [(full[-1], "buffer full", MUTED)]
    for cc in CCS:
        g = e2[e2["pair"] == f"{cc}-vs-{cc}"]
        agg = g.groupby("buffer_bdp").agg(med=("q_p50_pkts", "mean"), no_eq=("no_eq", "mean")).reindex(E2_BUFFERS)
        med = agg["med"] * ms_per_pkt
        c = CC_COLORS[cc]
        hollow = (agg["no_eq"] > 0.5).to_numpy()
        ax_q.plot(xs, med, color=c, lw=1.6, ls="--" if hollow.any() else "-")
        for x, y, h in zip(xs, med, hollow):
            _marker(ax_q, x, y, c, h)
        ends.append((float(med.iloc[-1]), CC_LABEL[cc] + (" †" if hollow[-1] else "")))
    ax_q.annotate("1 BDP", (0, 50), xytext=(-2, 2), textcoords="offset points", fontsize=6.5, color=MUTED,
                  ha="left", va="bottom")
    ax_q.set_xticks(xs, [f"{b:g}" for b in E2_BUFFERS])
    ax_q.set_xlim(-0.3, len(xs) - 0.7)
    ax_q.set_ylim(0, 430)
    ax_q.set_xlabel("buffer (BDP; 1 BDP = 50 ms)")
    ax_q.set_ylabel("median queueing delay (ms)")
    ax_q.set_title("(c) Queue, 2 flows", loc="left")
    direct_labels(ax_q, xs[-1], ends, min_gap=0.1, dx=4, fontsize=LABEL_FS)
    ax_q.grid(axis="x", visible=False)
    return _save(fig, out, "short_results")


# ---------------------------------------------------------------- fits: price response, NUM

def short_fits(flows: pd.DataFrame, runs: pd.DataFrame, fit_price: pd.DataFrame, err: pd.DataFrame,
               out: Path, ref_rtt_ms: float = 100.0) -> Path:
    fig, (ax_f, ax_n) = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.0),
                                     gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.42})
    homo = same_algorithm(flows)
    ends = []
    for cc in CCS:
        fp = fit_price[(fit_price["cc"] == cc) & (fit_price["rtt_col"] == PRIMARY_RTT)
                       & (fit_price["price_col"] == PRIMARY_PRICE)].iloc[0]
        h = homo[homo["cc"] == cc]
        d = h[(h["loss_episodes"] >= MIN_LOSS_EPISODES) & (h[PRIMARY_PRICE] > 0) & (h[PRIMARY_RTT] > 0) & (h["x_mbps"] > 0)]
        adj = d["x_mbps"] * (d[PRIMARY_RTT] / ref_rtt_ms) ** fp["gamma"]
        c = CC_COLORS[cc]
        ax_f.scatter(d[PRIMARY_PRICE], adj, s=5, color=c, alpha=0.35, lw=0)
        p = np.geomspace(d[PRIMARY_PRICE].min(), d[PRIMARY_PRICE].max(), 40)
        y = np.exp(fp["intercept"]) * p ** (-1 / fp["alpha"]) * ref_rtt_ms ** -fp["gamma"]
        ax_f.plot(p, y, color=c, lw=1.8)
        word = "apparent α" if cc == "bbr" else "α"
        ends.append((cc, p, y, f"{CC_LABEL[cc]}: {word} = {fp['alpha']:.2f}"))
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_xlim(1.5e-6, 0.4)
    ax_f.set_ylim(1, 300)
    ax_f.yaxis.set_major_formatter(NUM)
    ax_f.set_xlabel("loss rate p (retransmitted / sent)")
    ax_f.set_ylabel(f"rate at {ref_rtt_ms:g} ms RTT (Mbps)")
    ax_f.set_title("(a) Price response (loss price, measured RTT)", loc="left")
    for k, (cc, p, y, text) in enumerate(ends):          # stacked in the empty lower-left corner
        ax_f.text(0.03, 0.27 - 0.1 * k, text, transform=ax_f.transAxes, fontsize=LABEL_FS, color=TEXT,
                  ha="left", va="center",
                  bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": CC_COLORS[cc], "lw": 0.9})

    e = err[(err["rtt_col"] == PRIMARY_RTT) & err["predicted"].astype(bool) & err["mixed"].astype(bool)]
    pts = explode_shares(e).merge(runs[["run_id", "no_eq"]], on="run_id", how="left")
    ax_n.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
    for cc in CCS:
        for hollow, g in pts[pts["cc"] == cc].groupby("no_eq"):
            ax_n.scatter(g["share_hat"], g["share"], s=12, linewidths=0.9, edgecolors=CC_COLORS[cc],
                         facecolors="white" if hollow else CC_COLORS[cc], alpha=0.85, zorder=3)
    deep = pts[(pts["cc"] == "bbr") & (pts["buffer_bdp"] >= 4)]
    ax_n.annotate(f"BBR, 4–8 BDP:\npredicted {pct_range(deep['share_hat'])},\nmeasured {pct_range(deep['share'])}",
                  (deep["share_hat"].mean(), deep["share"].mean()), xytext=(0.50, 0.04), textcoords="axes fraction",
                  fontsize=6.5, color=TEXT_2, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    ax_n.set_xlim(-0.02, 1.02)
    ax_n.set_ylim(-0.02, 1.02)
    ax_n.set_aspect("equal")
    ax_n.xaxis.set_major_formatter(PCT)
    ax_n.yaxis.set_major_formatter(PCT)
    ax_n.set_xlabel("share predicted by NUM")
    ax_n.set_ylabel("measured share")
    ax_n.set_title("(b) NUM, mixed pairs (out of sample)", loc="left")
    handles = [Line2D([], [], ls="none", marker="o", ms=4, color=CC_COLORS[c], label=CC_LABEL[c]) for c in CCS]
    handles.append(Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=TEXT_2, label="†"))
    ax_n.legend(handles=handles, loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2,
                labelspacing=0.25, fontsize=6.5)
    return _save(fig, out, "short_fits")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="results/processed")
    ap.add_argument("--out", default="results/figures/short")
    args = ap.parse_args(argv)
    processed, out = Path(args.processed), Path(args.out)
    flows, runs = load_processed(processed), load_runs(processed)
    fit_price = pd.read_csv(processed / "fit_price.csv")
    err = pd.read_csv(processed / "num_errors.csv")
    with mpl.rc_context(STYLE):
        for path in (short_results(flows, runs, out), short_fits(flows, runs, fit_price, err, out)):
            print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
