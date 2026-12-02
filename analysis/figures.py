"""Cross-run figures for the report: one per required output, plus the fit summary.

    python -m analysis.figures [--processed results/processed] [--raw results/raw] [--out results/figures/summary]

    fig1_pairings        rate allocation and Jain index per pairing and buffer (E2)
    fig2_rtt_fairness    rate ratio and Jain index vs the second flow's RTT (E1, two flows)
    fig3a_queue_distribution  queue percentiles, same-algorithm pairs, per buffer (E2)
    fig3b_queue_mean     mean queue occupancy per pairing vs buffer (E2)
    fig4_price_response  RTT-adjusted rate vs loss rate with the fitted demand curve
    fig5_num_prediction  NUM-predicted vs measured shares, same-algorithm and mixed runs
    fig6_fit_summary     α and γ estimates with 95% CIs against theory

Inputs are the tables written by `analysis.parse` and `analysis.fit`. fig3a also reads the
raw qdisc logs and caches per-run queue-delay quantiles in results/processed/queue_quantiles.csv.

fig4 uses one specification for all three algorithms: loss rate as the price and the
measured smoothed RTT (srtt), the RTT the congestion controller sees. fig5 and fig6 also
show the configured-RTT specification. Runs marked † are loss-based runs with fewer than
MIN_LOSS_EPISODES loss episodes in the window (deep-buffer Reno): their split is frozen at
slow-start exit, not an equilibrium. They are drawn hollow and are excluded from the fits.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.fit import FIT_EXPS, load_processed, same_algorithm
from analysis.parse import parse_qdisc_log
from analysis.plots import CC_COLORS, MUTED, SURFACE, TEXT, TEXT_2, plt  # plots sets the shared style
from analysis.qa import LOSS_BASED, MIN_LOSS_EPISODES
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from tcpnum.config import RunConfig

CCS = ("reno", "cubic", "bbr")
CC_LABEL = {"reno": "Reno", "cubic": "CUBIC", "bbr": "BBR"}
PRIMARY_RTT, PRIMARY_PRICE = "srtt_ms", "loss_rate"
RTT_NAME = {"srtt_ms": "measured RTT (srtt)", "rtt_ms": "configured RTT"}
THEORY_ALPHA = {"reno": 2.0, "cubic": 4 / 3}
THEORY_GAMMA = {"reno": 1.0, "cubic": 0.25}
E2_BUFFERS = (0.25, 1.0, 4.0, 8.0)
SAME = ("reno-vs-reno", "cubic-vs-cubic", "bbr-vs-bbr")
MIXED = ("reno-vs-cubic", "reno-vs-bbr", "cubic-vs-bbr")
WIRE_BYTES = 1514                       # MTU + Ethernet header: what tc counts per full packet
QUANTILES = np.linspace(0, 1, 201)
DAGGER = (f"† no equilibrium: Reno saw fewer than {MIN_LOSS_EPISODES} loss episodes in the window, so the "
          "split is still the one it left slow start with. Excluded from the fits.")
PCT = FuncFormatter(lambda v, _: f"{v:.0%}")
NUM = FuncFormatter(lambda v, _: f"{v:g}")


# ---------------------------------------------------------------- data helpers

def no_equilibrium(runs: pd.DataFrame) -> pd.Series:
    """Loss-based runs that saw too few loss episodes to be at their AIMD equilibrium."""
    loss_based = runs["ccs"].str.split("+").map(lambda c: bool(LOSS_BASED & set(c)))
    return loss_based & (runs["loss_episodes"] < MIN_LOSS_EPISODES)


def pairing(name: str) -> str:
    """'cubic-vs-bbr-buf0.25' -> 'cubic-vs-bbr'."""
    return name.rsplit("-buf", 1)[0]


def load_runs(processed: Path) -> pd.DataFrame:
    runs = pd.read_csv(processed / "runs.csv")
    runs = runs[runs["exp"].isin(FIT_EXPS) & runs["qa_ok"].astype(bool)].copy()
    runs["no_eq"] = no_equilibrium(runs)
    return runs


def queue_delay_quantiles(run_dir: Path) -> np.ndarray:
    """Quantiles (at QUANTILES) of the bottleneck queueing delay in the steady window, in ms."""
    cfg = RunConfig.from_dict(json.loads((run_dir / "config.json").read_text()))
    t0 = json.loads((run_dir / "meta.json").read_text())["t0"]
    q = parse_qdisc_log((run_dir / "qdisc.log").read_text())
    lo, hi = cfg.steady_window()
    t = q["t"] - t0
    backlog = q.loc[(t >= lo) & (t <= hi), "backlog_bytes"].to_numpy(dtype=float)
    return np.quantile(backlog * 8 / (cfg.bw_mbps * 1e6) * 1e3, QUANTILES)


def queue_quantile_table(raw_root: Path, runs: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """Long table (run_id, level, delay_ms), reusing cached runs and adding missing ones."""
    tab = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["run_id", "level", "delay_ms"])
    missing = runs[~runs["run_id"].isin(set(tab["run_id"]))]
    new = [pd.DataFrame({"run_id": r.run_id, "level": QUANTILES,
                         "delay_ms": queue_delay_quantiles(raw_root / r.exp / r.run_id)})
           for r in missing.itertuples()]
    if new:
        tab = pd.concat([tab, *new], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(cache, index=False)
    return tab[tab["run_id"].isin(set(runs["run_id"]))]


def pct_range(v: pd.Series) -> str:
    lo, hi = f"{v.min():.0%}", f"{v.max():.0%}"
    return lo if lo == hi else f"{lo}–{hi}"


def explode_shares(err: pd.DataFrame) -> pd.DataFrame:
    """One row per flow: measured and NUM-predicted share, from num_errors.csv's packed columns."""
    rows = []
    for e in err.itertuples():
        for i, (cc, s, s_hat) in enumerate(zip(e.ccs.split("+"), e.shares.split("/"), e.shares_hat.split("/"))):
            rows.append({"run_id": e.run_id, "exp": e.exp, "buffer_bdp": e.buffer_bdp, "rtt_col": e.rtt_col,
                         "flow": i, "cc": cc, "share": float(s), "share_hat": float(s_hat), "mixed": e.mixed})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- layout helpers

def spread(ys: list[float], min_gap: float, lo: float = 0.0, hi: float = 1.0) -> list[float]:
    """Move label positions (axes fractions) apart to at least min_gap, keeping their order."""
    if not ys:
        return []
    order = np.argsort(ys, kind="stable")
    v = np.asarray(ys, dtype=float)[order]
    for i in range(1, len(v)):
        v[i] = max(v[i], v[i - 1] + min_gap)
    if v[-1] > hi:
        v[-1] = hi
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], v[i + 1] - min_gap)
    v = np.maximum(v, lo)
    out = np.empty_like(v)
    out[order] = v
    return out.tolist()


def direct_labels(ax, x: float, items: list[tuple], min_gap: float = 0.07, dx: float = 5,
                  fontsize: float = 8) -> None:
    """Label line ends at data x, spread vertically so they don't collide. items: (y, text[, color]).
    Needs final y limits."""
    if not items:
        return
    to_axes = ax.transAxes.inverted()
    fracs = [to_axes.transform(ax.transData.transform((x, it[0])))[1] for it in items]
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for f, it in zip(spread(fracs, min_gap, 0.02, 0.98), items):
        ax.annotate(it[1], (x, f), xycoords=trans, xytext=(dx, 0), textcoords="offset points", va="center",
                    ha="left", fontsize=fontsize, color=it[2] if len(it) > 2 else TEXT_2, annotation_clip=False)


def cc_handles(ccs=CCS, line: bool = False) -> list:
    if line:
        return [Line2D([], [], color=CC_COLORS[c], lw=2, marker="o", ms=5, label=CC_LABEL[c]) for c in ccs]
    return [Patch(color=CC_COLORS[c], label=CC_LABEL[c]) for c in ccs]


def _wrap(fig, text: str, fontsize: float) -> str:
    width = int(fig.get_figwidth() * 72 * 0.98 / (fontsize * 0.53))
    return "\n".join(textwrap.fill(par, width) for par in text.split("\n"))


def frame(fig, title: str, subtitle: str = "", handles: list | None = None, notes: list[str] = (),
          panel_title_pts: float = 26, xlabel_pts: float = 40) -> None:
    """Title, subtitle and legend stacked top-left at fixed point offsets; notes under the x labels.
    Moves the subplot area to make room, so call it after creating the axes."""
    H = fig.get_figheight() * 72
    y = 1 - 2 / H
    fig.text(0.012, y, title, fontsize=11, fontweight="bold", color=TEXT, va="top")
    y -= 19 / H
    if subtitle:
        sub = _wrap(fig, subtitle, 8.5)
        fig.text(0.012, y, sub, fontsize=8.5, color=TEXT_2, va="top", linespacing=1.35)
        y -= (12 * (sub.count("\n") + 1) + 5) / H
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.008, y), ncol=len(handles), fontsize=8,
                   borderaxespad=0, borderpad=0, handlelength=1.8, columnspacing=1.6)
        y -= 17 / H
    fig.subplots_adjust(top=y - panel_title_pts / H)
    if notes:
        text = _wrap(fig, "\n".join(notes), 7.5)
        fig.text(0.012, fig.subplotpars.bottom - xlabel_pts / H, text, fontsize=7.5, color=TEXT_2, va="top",
                 linespacing=1.45)


def save(fig, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_dir / f"{stem}.png"


def _buffer_axis(ax, xs) -> None:
    ax.set_xticks(xs, [f"{b:g}" for b in E2_BUFFERS])
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- 1. pairings

def fig_pairings(flows: pd.DataFrame, runs: pd.DataFrame, out: Path) -> Path:
    f = flows[flows["exp"] == "e2_pairings"].assign(pairing=lambda d: d["name"].map(pairing))
    r = runs.set_index("run_id")
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), sharey=True)
    fig.subplots_adjust(hspace=0.45, wspace=0.08)
    xs = np.arange(len(E2_BUFFERS))
    width = 0.62
    for ax, pair in zip(axes.flat, SAME + MIXED):
        a, b = pair.split("-vs-")                  # flow 0 runs a, flow 1 runs b
        for xi, buf in zip(xs, E2_BUFFERS):
            s0 = f[(f["pairing"] == pair) & (f["buffer_bdp"] == buf) & (f["flow"] == 0)].set_index("run_id")["share"]
            if s0.empty:
                continue
            m = float(s0.mean())
            ax.bar(xi, m, width, color=CC_COLORS[a], edgecolor=SURFACE, linewidth=1.5)
            ax.bar(xi, 1 - m, width, bottom=m, color=CC_COLORS[b], edgecolor=SURFACE, linewidth=1.5)
            ax.plot([xi, xi], [s0.min(), s0.max()], color=TEXT, lw=1.2, solid_capstyle="butt")
            for lo, size in ((0.0, m), (m, 1 - m)):
                if size >= 0.12:
                    ax.text(xi, lo + size / 2, f"{size:.0%}", ha="center", va="center", fontsize=8, color=TEXT)
                else:
                    ax.text(xi + width / 2 + 0.03, lo + size / 2, f"{size:.0%}", ha="left", va="center",
                            fontsize=7, color=TEXT_2)
            here = r.loc[s0.index]
            dagger = "†" if here["no_eq"].mean() > 0.5 else ""
            ax.text(xi, 1.03, f"J {here['jain'].mean():.2f}{dagger}", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT_2)
        ax.set_title(f"{CC_LABEL[a]} vs {CC_LABEL[b]}", loc="left")
        _buffer_axis(ax, xs)
        ax.set_xlim(-0.6, len(xs) - 0.4)
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
        ax.yaxis.set_major_formatter(PCT)
    axes[1, 1].set_xlabel("buffer (BDP at 50 ms; 1 BDP = 417 packets)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of goodput")
    frame(fig, "Rate allocation and Jain index per pairing",
          "E2: two flows, equal 50 ms RTT, 100 Mbps bottleneck. Bottom segment = first-named algorithm. Bars: mean "
          "share over 3 repetitions; black line: range of the bottom flow's share across them. J = Jain index "
          "(mean of 3).", cc_handles(), [DAGGER])
    return save(fig, out, "fig1_pairings")


# ---------------------------------------------------------------- 2. RTT fairness

def fig_rtt_fairness(flows: pd.DataFrame, runs: pd.DataFrame, out: Path) -> Path:
    f = flows[(flows["exp"] == "e1_rtt") & (flows["n_flows"] == 2)]
    rates = f.pivot_table(index="run_id", columns="flow", values="x_mbps")
    d = (f[f["flow"] == 1].set_index("run_id")[["cc", "rtt_ms", "buffer_bdp"]]
         .join(rates.rename(columns={0: "xa", 1: "xb"}))
         .join(runs.set_index("run_id")[["jain", "no_eq", "buffer_pkts"]]))
    d["ratio"] = d["xb"] / d["xa"]
    bufs = sorted(d["buffer_bdp"].unique())
    rtts = np.array(sorted(d["rtt_ms"].unique()))
    fig, axes = plt.subplots(2, len(bufs), figsize=(9.6, 7.2), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [3, 2]})
    fig.subplots_adjust(hspace=0.12, wspace=0.24)
    for col, buf in enumerate(bufs):
        for row, val in enumerate(("ratio", "jain")):
            ax = axes[row, col]
            ends = []
            for cc in CCS:
                g = d[(d["cc"] == cc) & (d["buffer_bdp"] == buf)]
                if g.empty:
                    continue
                c = CC_COLORS[cc]
                center = (lambda s: float(np.exp(np.log(s).mean()))) if val == "ratio" else "mean"
                agg = g.groupby("rtt_ms").agg(v=(val, center), no_eq=("no_eq", "mean"))
                hollow = agg["no_eq"] > 0.5
                ax.scatter(g["rtt_ms"], g[val], s=9, color=c, alpha=0.45, lw=0, zorder=2)
                ax.plot(agg.index, agg["v"], color=c, lw=2, ls="--" if hollow.any() else "-", zorder=3)
                for filled, sub in ((True, agg[~hollow]), (False, agg[hollow])):
                    ax.plot(sub.index, sub["v"], ls="none", marker="o", ms=5.5, mec=c, mew=1.5,
                            mfc=c if filled else SURFACE, zorder=4)
                ends.append((float(agg["v"].iloc[-1]), CC_LABEL[cc] + (" †" if hollow.iloc[-1] else "")))
            if val == "ratio":
                ax.set_yscale("log")
                ax.set_ylim(0.035, 25)
                ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]))
                ax.yaxis.set_major_formatter(NUM)
                ax.yaxis.set_minor_locator(NullLocator())
                for gamma, name in ((1.0, r"RTT$^{-1}$"), (0.25, r"RTT$^{-1/4}$")):
                    ax.plot(rtts, (rtts / rtts[0]) ** -gamma, ls=":", color=MUTED, lw=1.2, zorder=1)
                    ends.append(((rtts[-1] / rtts[0]) ** -gamma, name, MUTED))
                ax.set_title(f"buffer {buf:g} BDP at 100 ms ({int(g['buffer_pkts'].iat[0])} packets)", loc="left")
            else:
                ax.set_ylim(0.5, 1.03)
            ax.set_xscale("log")
            ax.set_xlim(8.5, 235)
            ax.xaxis.set_major_locator(FixedLocator(rtts))
            ax.xaxis.set_major_formatter(NUM)
            ax.xaxis.set_minor_locator(NullLocator())
            direct_labels(ax, rtts[-1], ends, min_gap=0.065 if val == "ratio" else 0.1)
    axes[0, 0].set_ylabel("rate ratio  flow B / flow A  (log)")
    axes[1, 0].set_ylabel("Jain index")
    for ax in axes[1]:
        ax.set_xlabel("RTT of flow B (ms); flow A has 10 ms")
    handles = cc_handles(line=True) + [
        Line2D([], [], color=MUTED, ls=":", lw=1.2, label="guides: ratio = (RTT_B / 10 ms)^-γ"),
        Line2D([], [], color=TEXT_2, ls="--", lw=1.5, marker="o", mfc=SURFACE, mec=TEXT_2, label="† no equilibrium")]
    frame(fig, "RTT fairness: two flows of one algorithm, 10 ms vs 10–200 ms",
          "E1: 100 Mbps. Lines: mean over 3 repetitions (geometric mean for the ratio); dots: single runs. "
          "Above 1, the longer-RTT flow gets more.", handles,
          ["Guides: γ = 1 is Reno's theory and γ = 1/4 CUBIC's, both stated for the full RTT. Against the configured "
           "RTT used here, the shared queueing delay compresses the RTT ratio, so the measured ratios sit at or "
           "above the guides.", DAGGER])
    return save(fig, out, "fig2_rtt_fairness")


# ---------------------------------------------------------------- 3. queue occupancy

def fig_queue_distribution(runs: pd.DataFrame, quantiles: pd.DataFrame, out: Path) -> Path:
    e2 = runs[runs["exp"] == "e2_pairings"].assign(pairing=lambda d: d["name"].map(pairing))
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    fig.subplots_adjust(left=0.13, right=0.86)
    ink = blended_transform_factory(ax.transAxes, ax.transData)
    y, ticks, labels = 0.0, [], []
    for buf in E2_BUFFERS:
        sub = e2[e2["buffer_bdp"] == buf]
        pkts = int(sub["buffer_pkts"].iat[0])
        full_ms = pkts * WIRE_BYTES * 8 / (sub["bw_mbps"].iat[0] * 1e6) * 1e3
        ax.text(0.005, y, f"{buf:g} BDP: {pkts} packets, {full_ms:.0f} ms when full", transform=ink,
                fontsize=8.5, fontweight="bold", color=TEXT, va="center")
        y -= 0.8
        for cc in CCS:
            g = sub[sub["pairing"] == f"{cc}-vs-{cc}"]
            qf = quantiles[quantiles["run_id"].isin(g["run_id"])]
            if qf.empty:
                continue
            curve = qf.groupby("level")["delay_ms"].mean()        # average of the reps' quantile functions
            p5, p25, p50, p75, p95 = np.interp([0.05, 0.25, 0.5, 0.75, 0.95], curve.index, curve.values)
            hollow = g["no_eq"].mean() > 0.5
            c, alpha = CC_COLORS[cc], 0.45 if hollow else 1.0
            ax.plot([p5 / full_ms, p95 / full_ms], [y, y], color=c, lw=1.5, alpha=alpha, solid_capstyle="butt")
            ax.plot([p25 / full_ms, p75 / full_ms], [y, y], color=c, lw=9, alpha=alpha, solid_capstyle="butt")
            ax.plot([p50 / full_ms], [y], ls="none", marker="|", ms=13, mew=2.2, color=TEXT)
            ax.annotate(f"{p50:.0f} ms", (1.0, y), xycoords=ink, xytext=(8, 0), textcoords="offset points",
                        fontsize=8, color=TEXT_2, va="center", annotation_clip=False)
            ticks.append(y)
            labels.append(CC_LABEL[cc] + (" †" if hollow else ""))
            y -= 0.62
        y -= 0.45
    ax.annotate("median", (1.0, 0.0), xycoords=ink, xytext=(8, 0), textcoords="offset points", fontsize=8,
                fontweight="bold", color=TEXT_2, va="center", annotation_clip=False)
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + 0.4, 0.45)
    ax.set_xlim(0, 1.0)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("queue length as a share of the buffer")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], color=TEXT_2, lw=1.5, label="5th–95th percentile"),
               Line2D([], [], color=TEXT_2, lw=8, label="25th–75th percentile"),
               Line2D([], [], ls="none", marker="|", ms=11, mew=2.2, color=TEXT, label="median")]
    frame(fig, "Bottleneck queue: how full it runs, two flows of one algorithm",
          "E2: equal 50 ms RTT, so 1 BDP of queue = 50 ms. Queue sampled every 20 ms over the steady window; "
          "percentiles average the 3 repetitions' quantile functions.", handles,
          [DAGGER + " Drawn faded."], panel_title_pts=8)
    return save(fig, out, "fig3a_queue_distribution")


def fig_queue_mean(runs: pd.DataFrame, out: Path) -> Path:
    e2 = runs[runs["exp"] == "e2_pairings"].assign(
        pairing=lambda d: d["name"].map(pairing), occ=lambda d: d["q_mean_pkts"] / d["buffer_pkts"],
        bdp=lambda d: d["q_mean_pkts"] / (d["buffer_pkts"] / d["buffer_bdp"]))
    xs = np.arange(len(E2_BUFFERS))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    fig.subplots_adjust(wspace=0.3)
    for ax, group, title in ((axes[0], SAME, "Same algorithm"), (axes[1], MIXED, "Mixed algorithms")):
        ends = []
        for k, pair in enumerate(group):
            a, b = pair.split("-vs-")
            g = e2[e2["pairing"] == pair]
            agg = g.groupby("buffer_bdp").agg(occ=("occ", "mean"), lo=("occ", "min"), hi=("occ", "max"),
                                              bdp=("bdp", "mean"), no_eq=("no_eq", "mean")).reindex(E2_BUFFERS)
            x = xs + (k - 1) * 0.07
            hollow = (agg["no_eq"] > 0.5).to_numpy()
            if a == b:
                color, line = CC_COLORS[a], {"lw": 2}
                label = CC_LABEL[a]
            else:
                color, line = TEXT_2, {"lw": 1.5, "ls": "--"}
                label = f"{CC_LABEL[a]} + {CC_LABEL[b]}"
            ax.vlines(x, agg["lo"], agg["hi"], color=color, lw=1, alpha=0.8)
            ax.plot(x, agg["occ"], color=color, **line)
            for xi, yi, h in zip(x, agg["occ"], hollow):
                if a == b:
                    ax.plot([xi], [yi], ls="none", marker="o", ms=6, mec=color, mew=1.5, mfc=SURFACE if h else color)
                else:     # half-filled: the two algorithms in the mix
                    ax.plot([xi], [yi], ls="none", marker="o", ms=8, fillstyle="left", mfc=CC_COLORS[a],
                            mfcalt=CC_COLORS[b], mec=TEXT_2, mew=0.8)
            if a == b == "bbr":
                for xi, yi, bd, buf in zip(x, agg["occ"], agg["bdp"], E2_BUFFERS):
                    if buf >= 4:
                        ax.annotate(f"{bd:.1f} BDP", (xi, yi), xytext=(0, -12), textcoords="offset points",
                                    ha="center", fontsize=7, color=TEXT_2)
            ends.append((float(agg["occ"].iloc[-1]), label + (" †" if hollow[-1] else "")))
        ax.set_title(title, loc="left")
        _buffer_axis(ax, xs)
        ax.set_xlim(-0.4, len(xs) - 0.6)
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_xlabel("buffer (BDP at 50 ms)")
        direct_labels(ax, xs[-1] + 0.1, ends, min_gap=0.075)
    axes[0].set_ylabel("mean queue / buffer size")
    frame(fig, "Bottleneck queue occupancy per pairing",
          "E2: two flows, equal 50 ms RTT. Points: mean over 3 repetitions; vertical lines: range across "
          "repetitions. Half-filled markers show the two algorithms in a mix.", None, [DAGGER])
    return save(fig, out, "fig3b_queue_mean")


# ---------------------------------------------------------------- 4. price response

def fig_price_response(flows: pd.DataFrame, fit_price: pd.DataFrame, out: Path, ref_rtt_ms: float = 100.0) -> Path:
    homo = same_algorithm(flows)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for ax, cc in zip(axes, CCS):
        fp = fit_price[(fit_price["cc"] == cc) & (fit_price["rtt_col"] == PRIMARY_RTT)
                       & (fit_price["price_col"] == PRIMARY_PRICE)].iloc[0]
        h = homo[homo["cc"] == cc]
        d = h[(h["loss_episodes"] >= MIN_LOSS_EPISODES) & (h[PRIMARY_PRICE] > 0) & (h[PRIMARY_RTT] > 0)
              & (h["x_mbps"] > 0)]
        adj = d["x_mbps"] * (d[PRIMARY_RTT] / ref_rtt_ms) ** fp["gamma"]
        ax.scatter(d[PRIMARY_PRICE], adj, s=12, color=CC_COLORS[cc], alpha=0.55, lw=0)
        p = np.geomspace(d[PRIMARY_PRICE].min(), d[PRIMARY_PRICE].max(), 50)
        ax.plot(p, np.exp(fp["intercept"]) * p ** (-1 / fp["alpha"]) * ref_rtt_ms ** -fp["gamma"], color=TEXT, lw=1.5)
        if cc in THEORY_ALPHA:     # theory slope through the data's centre, for the eye
            lp, ly = np.log(d[PRIMARY_PRICE]).mean(), np.log(adj).mean()
            ax.plot(p, np.exp(ly - (np.log(p) - lp) / THEORY_ALPHA[cc]), color=TEXT_2, lw=1.2, ls=(0, (4, 3)))
        zero = h[~(h[PRIMARY_PRICE] > 0)]
        lines = [f"{'apparent α̂' if cc == 'bbr' else 'α̂'} = {fp['alpha']:.2f}  [{fp['alpha_lo']:.2f}, {fp['alpha_hi']:.2f}]",
                 f"γ̂ = {fp['gamma']:.2f},  R² = {fp['r2']:.2f}",
                 f"{int(fp['n_obs'])} flows in {int(fp['n_runs'])} runs"]
        if cc in THEORY_ALPHA:
            lines.append(f"theory α = {THEORY_ALPHA[cc]:.3g} (dashed)")
        if len(zero):
            lines.append(f"+ {len(zero)} flows with zero loss, not shown")
        ax.text(0.03, 0.03, "\n".join(lines), transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5,
                color=TEXT_2, linespacing=1.45, bbox={"boxstyle": "square,pad=0.3", "fc": SURFACE, "ec": "none"})
        ax.set_title(CC_LABEL[cc], loc="left")
        ax.set_xscale("log")
        ax.set_yscale("log")
    axes[1].set_xlabel("loss rate p (retransmitted / sent segments, log)")
    axes[0].set_ylabel(f"rate adjusted to {ref_rtt_ms:g} ms RTT (Mbps, log)")
    axes[0].yaxis.set_major_formatter(NUM)
    handles = [Line2D([], [], color=TEXT, lw=1.5, label="fitted demand curve  x = (w / p)^(1/α)"),
               Line2D([], [], color=TEXT_2, lw=1.2, ls=(0, (4, 3)), label="slope from theory")]
    frame(fig, "Price response: each flow's rate against its loss rate",
          "Same-algorithm runs from E1–E3 with ≥ 3 loss episodes. Fit: log x = c − (1/α)·log p − γ·log srtt; "
          "95% CIs from a bootstrap over runs. Rates are adjusted to a common RTT with the fitted γ, so the "
          "slope is −1/α.", handles,
          ["BBR doesn't react to loss. In single-algorithm runs each flow gets C/N anyway, and BBR's own overshoot "
           "raises p as N grows, so a demand curve fits with no price response behind it."])
    return save(fig, out, "fig4_price_response")


# ---------------------------------------------------------------- 5. NUM prediction

def fig_num_prediction(err: pd.DataFrame, runs: pd.DataFrame, out: Path) -> Path:
    e = err[err["predicted"].astype(bool)].merge(runs[["run_id", "no_eq"]], on="run_id", how="left")
    e["mixed"] = e["mixed"].astype(bool)
    pts = explode_shares(e).merge(runs[["run_id", "no_eq"]], on="run_id", how="left")
    cols = (("Same algorithm, mixed RTTs (E1)", lambda x: (x["exp"] == "e1_rtt") & ~x["mixed"]),
            ("Mixed algorithms, equal 50 ms RTT (E2)", lambda x: x["mixed"]))
    rows = ("srtt_ms", "rtt_ms")
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 9.4), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.08, hspace=0.12)
    for i, rtt_col in enumerate(rows):
        for j, (title, sel) in enumerate(cols):
            ax = axes[i, j]
            er = e[(e["rtt_col"] == rtt_col) & sel(e)]
            sub = pts[pts["run_id"].isin(set(er["run_id"])) & (pts["rtt_col"] == rtt_col)]
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", zorder=1)
            for cc in CCS:
                for hollow, gg in sub[sub["cc"] == cc].groupby("no_eq"):
                    ax.scatter(gg["share_hat"], gg["share"], s=18, zorder=3, linewidths=1.1,
                               facecolors=SURFACE if hollow else CC_COLORS[cc], edgecolors=CC_COLORS[cc],
                               alpha=0.9 if hollow else 0.6)
            eq = er[~er["no_eq"].astype(bool)]
            text = f"mean |share error| per run: {er['share_mae'].mean():.3f} ({len(er)} runs)"
            if len(eq) < len(er):
                text += f"; without †: {eq['share_mae'].mean():.3f} ({len(eq)})"
            ax.text(0, 1.015, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=TEXT_2)
            if j == 1:
                deep = sub[(sub["cc"] == "bbr") & (sub["buffer_bdp"] >= 4)]
                if len(deep):
                    ax.annotate(f"BBR at 4–8 BDP: NUM gives it\n{pct_range(deep['share_hat'])}, "
                                f"it gets {pct_range(deep['share'])}",
                                (deep["share_hat"].mean(), deep["share"].mean()), xytext=(0.42, 0.16),
                                textcoords="axes fraction", fontsize=7.5, color=TEXT_2, ha="left",
                                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_aspect("equal")
            ax.xaxis.set_major_formatter(PCT)
            ax.yaxis.set_major_formatter(PCT)
            if i == 0:
                ax.set_title(title, loc="left", pad=18)
            if i == 1:
                ax.set_xlabel("share predicted by NUM")
            if j == 0:
                ax.set_ylabel(f"measured share\n(fit with {RTT_NAME[rtt_col]})")
    handles = cc_handles() + [Line2D([], [], ls="none", marker="o", mfc=SURFACE, mec=TEXT_2, label="† no equilibrium"),
                              Line2D([], [], color=MUTED, ls="--", lw=1, label="perfect prediction")]
    frame(fig, "How well NUM predicts the split",
          "Each algorithm's fitted utility (loss price) goes into the single-link NUM with one shared price. "
          "Capacity is each run's measured total, so only the split is predicted. Mixed-algorithm runs are out of "
          "sample: no mixed run was used in any fit.", handles, [DAGGER])
    return save(fig, out, "fig5_num_prediction")


# ---------------------------------------------------------------- 6. fit summary

ALPHA_SPECS = (("srtt_ms", "loss_rate", "loss price, measured RTT"),
               ("rtt_ms", "loss_rate", "loss price, configured RTT"),
               ("rtt_ms", "queue_delay_ms", "queueing-delay price"))
LABEL_BOX = {"boxstyle": "square,pad=0.1", "fc": SURFACE, "ec": "none"}


def _forest(ax, rows: list[dict], theory: dict, xlim: tuple[float, float], xlabel: str, missing: str) -> None:
    """rows: dicts with cc, label, v, lo, hi (NaN v = no estimate). Grouped by algorithm, top to bottom."""
    y, yticks, ylabels = 0.0, [], []
    span = xlim[1] - xlim[0]
    for cc in CCS:
        group = [r for r in rows if r["cc"] == cc]
        if not group:
            continue
        ax.text(xlim[0] + 0.01 * span, y, CC_LABEL[cc], fontsize=8.5, fontweight="bold", color=TEXT, va="center")
        top = y
        y -= 0.9
        c = CC_COLORS[cc]
        for r in group:
            if np.isfinite(r["v"]):
                hi = min(r["hi"], xlim[1])
                ax.plot([max(r["lo"], xlim[0]), hi], [y, y], color=c, lw=2, solid_capstyle="butt", zorder=3)
                if r["hi"] > xlim[1]:
                    ax.annotate("", (xlim[1], y), xytext=(xlim[1] - 0.02 * span, y),
                                arrowprops={"arrowstyle": "->", "color": c, "lw": 1.5})
                ax.plot([r["v"]], [y], marker="o", ms=6.5, color=c, mec=SURFACE, mew=1, zorder=4)
                ax.annotate(f"{r['v']:.2f}", (r["v"], y), xytext=(0, 5), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7, color=TEXT_2, bbox=LABEL_BOX, zorder=5)
            else:
                ax.text(xlim[0] + 0.03 * span, y, missing, fontsize=7.5, color=TEXT_2, va="center", ha="left",
                        bbox=LABEL_BOX, zorder=5)
            yticks.append(y)
            ylabels.append(r["label"])
            y -= 0.7
        if cc in theory:
            ax.plot([theory[cc]] * 2, [top - 0.3, y + 0.35], color=TEXT, lw=1, ls=(0, (2, 2)), zorder=1)
            ax.annotate(f"theory {theory[cc]:.3g}", (theory[cc], top), xytext=(0, 0), textcoords="offset points",
                        fontsize=7, color=TEXT, va="center", ha="center")
        y -= 0.35
    ax.set_yticks(yticks, ylabels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + 0.3, 0.4)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def fig_fit_summary(fit_price: pd.DataFrame, fit_rtt: pd.DataFrame, out: Path) -> Path:
    alpha_rows = []
    for cc in CCS:
        for rtt_col, price_col, label in ALPHA_SPECS:
            fp = fit_price[(fit_price["cc"] == cc) & (fit_price["rtt_col"] == rtt_col)
                           & (fit_price["price_col"] == price_col)]
            if fp.empty:
                continue
            fp = fp.iloc[0]
            ok = bool(fp["valid"])
            alpha_rows.append({"cc": cc, "label": label, "v": fp["alpha"] if ok else np.nan, "lo": fp["alpha_lo"],
                               "hi": fp["alpha_hi"] if np.isfinite(fp["alpha_hi"]) else np.inf})
    gamma_rows = []
    for cc in CCS:
        for col, label in (("rtt_ms", "RTT split, configured RTT"), ("srtt_ms", "RTT split, measured RTT")):
            fr = fit_rtt[(fit_rtt["cc"] == cc) & (fit_rtt["rtt_col"] == col) & (fit_rtt["buffer_bdp"].astype(str) == "all")]
            if len(fr):
                fr = fr.iloc[0]
                gamma_rows.append({"cc": cc, "label": label, "v": fr["gamma"], "lo": fr["gamma_lo"], "hi": fr["gamma_hi"]})
        for rtt_col, label in (("srtt_ms", "price fit, measured RTT"), ("rtt_ms", "price fit, configured RTT")):
            fp = fit_price[(fit_price["cc"] == cc) & (fit_price["rtt_col"] == rtt_col) & (fit_price["price_col"] == "loss_rate")]
            if len(fp):
                fp = fp.iloc[0]
                gamma_rows.append({"cc": cc, "label": label, "v": fp["gamma"], "lo": fp["gamma_lo"], "hi": fp["gamma_hi"]})
    fig, (ax_a, ax_g) = plt.subplots(1, 2, figsize=(11, 5.6))
    fig.subplots_adjust(wspace=0.62, left=0.17)
    _forest(ax_a, alpha_rows, THEORY_ALPHA, (0, 3.5), "α (utility curvature)", "no finite α: rate doesn't fall with this price")
    _forest(ax_g, gamma_rows, THEORY_GAMMA, (-4.5, 2), "γ   (x ∝ RTT^-γ;  γ < 0: the longer RTT gets more)", "")
    ax_g.axvline(0, color=MUTED, lw=1, zorder=0)
    ax_a.set_title("Best-fit α", loc="left")
    ax_g.set_title("RTT exponent γ", loc="left")
    frame(fig, "Fitted utility parameters, with 95% bootstrap CIs over runs",
          "Dotted lines: theory. α: price response, same-algorithm runs with ≥ 3 loss episodes. γ: RTT split "
          "(multi-RTT runs, run fixed effects) and price fit.", None,
          ["BBR's finite α under the loss price is an artefact of single-algorithm runs (see the price-response "
           "figure), and its mixed-run predictions fail in deep buffers. Measured RTT includes the queueing delay "
           "that all flows share, which compresses RTT ratios, so |γ| is larger against measured RTT than against "
           "configured RTT."])
    return save(fig, out, "fig6_fit_summary")


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="results/processed")
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/figures/summary")
    args = ap.parse_args(argv)
    processed, out = Path(args.processed), Path(args.out)
    flows, runs = load_processed(processed), load_runs(processed)
    fit_price = pd.read_csv(processed / "fit_price.csv")
    fit_rtt = pd.read_csv(processed / "fit_rtt.csv")
    err = pd.read_csv(processed / "num_errors.csv")
    same_e2 = runs[(runs["exp"] == "e2_pairings") & runs["name"].map(pairing).isin(SAME)]
    quantiles = queue_quantile_table(Path(args.raw), same_e2, processed / "queue_quantiles.csv")
    for path in (fig_pairings(flows, runs, out), fig_rtt_fairness(flows, runs, out),
                 fig_queue_distribution(runs, quantiles, out), fig_queue_mean(runs, out),
                 fig_price_response(flows, fit_price, out), fig_num_prediction(err, runs, out),
                 fig_fit_summary(fit_price, fit_rtt, out)):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
