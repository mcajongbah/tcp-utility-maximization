"""Per-flow and per-run metrics over the steady-state window.

Definitions (window [lo, hi] = RunConfig.steady_window(), seconds after t0):
    x_i        receiver-side goodput of flow i in the window (Mbps)
    J          Jain's index (Σx)² / (n Σx²)
    eta        utilisation Σx / (C · 1448/1514): 1.0 means the link carried max goodput
    p_i        loss rate: retransmitted segments / data segments sent in the window
    queue      bottleneck pfifo occupancy (packets) sampled in the window; delay = bytes·8 / C
    converge_s seconds after the last flow starts until the 5 s rolling share vector stays
               within total-variation distance `tol` of its steady-state value for `hold_s`
    drift_tv   total-variation distance between the share vectors of the window's first and
               second halves: 0 = the split did not move, so the window really is steady
    c_eff      the shaper's service rate (L2 Mbps): median over sample intervals in which the
               link was provably busy throughout (backlog at the interval start >= what C drains
               in it). The median shrugs off sampler timing jitter; NaN with < C_EFF_MIN_BUSY_S
               of such time (tiny buffers, or BBR's near-empty queue). eta_eff = Σx / (c_eff ·
               goodput fraction) corrects utilisation for any shaper shortfall.
    loss_episodes  bursts of bottleneck drops in the window (drops > LOSS_EPISODE_GAP_S apart
               start a new one). Loss-based TCP needs several sawtooth cycles in the window to
               be at its AIMD equilibrium; deep-buffer Reno can take minutes per cycle.
    stall_frac fraction of window time inside qdisc-sampler gaps > 5x its interval (a guard
               against the testbed pausing; see README)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis.parse import Run

# TCP payload per L2 frame: 1448 B MSS (with timestamps) in a 1514 B Ethernet frame.
GOODPUT_FRACTION = 1448 / 1514
# RTT QA. Pre-flight ping sees the empty queue: within max(10%, 3 ms) of configured (idle-VM
# ICMP pays vCPU wake-up latency: E0 saw +0.1..2.8 ms while TCP minrtt matched to 0.2 ms). TCP minrtt is only a LOWER bound check: a flow that
# joins a standing queue (CUBIC keeps the buffer full) never observes the bare path delay.
QA_PING_TOL, QA_PING_SLACK_MS = 0.10, 3.0
QA_MINRTT_FLOOR = 0.97     # minrtt >= 0.97 x configured: the delay really is on the data path
QA_STALL_FRAC = 0.05       # runs with more stalled time than this are suspect
LOSS_EPISODE_GAP_S = 0.5   # drops further apart than this belong to different congestion events
C_EFF_MIN_BUSY_S = 1.0     # c_eff needs at least this much provably-busy time


def jain(x) -> float:
    x = np.asarray(x, dtype=float)
    sq = float((x * x).sum())
    return float(x.sum() ** 2 / (len(x) * sq)) if sq > 0 else float("nan")


def window_sum(df: pd.DataFrame, col: str, lo: float, hi: float) -> float:
    """Sum of an interval-valued column, weighting each interval by its overlap with [lo, hi]."""
    if df.empty:
        return float("nan")
    length = (df["t_end"] - df["t_start"]).to_numpy()
    overlap = (np.minimum(df["t_end"], hi) - np.maximum(df["t_start"], lo)).clip(lower=0).to_numpy()
    frac = np.divide(overlap, length, out=np.zeros_like(overlap, dtype=float), where=length > 0)
    return float((df[col].to_numpy(dtype=float) * frac).sum())


def window_mean(df: pd.DataFrame, col: str, lo: float, hi: float) -> float:
    inside = df[(df["t_start"] >= lo) & (df["t_end"] <= hi)]
    return float(inside[col].mean()) if not inside.empty else float("nan")


def flow_table(run: Run) -> pd.DataFrame:
    cfg = run.cfg
    lo, hi = cfg.steady_window()
    span = hi - lo
    ping = {p["flow"]: p for p in run.meta.get("ping", [])}
    rows = []
    for i, (spec, f) in enumerate(zip(cfg.flows, run.flows)):
        sent_bytes = window_sum(f["sender"], "bytes", lo, hi)
        retrans = window_sum(f["sender"], "retransmits", lo, hi)
        segs = sent_bytes / f["mss"]
        row = {
            "exp": cfg.exp, "run_id": run.run_id, "name": cfg.name, "rep": cfg.rep, "flow": i,
            "cc": spec.cc, "cc_used": f["cc"], "rtt_ms": spec.rtt_ms, "start_s": spec.start_s,
            "n_flows": cfg.n_flows, "buffer_bdp": cfg.buffer_bdp, "buffer_pkts": cfg.buffer_pkts,
            "bw_mbps": cfg.bw_mbps,
            "ping_min_ms": ping.get(i, {}).get("min_ms"),
            "x_mbps": window_sum(f["receiver"], "bytes", lo, hi) * 8 / span / 1e6,
            "x_sender_mbps": sent_bytes * 8 / span / 1e6,
            "retrans": retrans, "segs": segs,
            "loss_rate": retrans / segs if segs > 0 else float("nan"),
            "srtt_ms": window_mean(f["sender"], "srtt_ms", lo, hi),
            "cwnd_pkts": window_mean(f["sender"], "cwnd_bytes", lo, hi) / f["mss"],
        }
        if not run.ss.empty:
            ss = run.ss[(run.ss["flow"] == i) & run.ss["t"].between(lo, hi)]
            if not ss.empty:
                data = ss[ss["local_port"] == ss.groupby("local_port")["bytes_acked"].max().idxmax()]
                row["minrtt_ms"] = float(data["minrtt_ms"].min())
                row["ss_srtt_ms"] = float(data["srtt_ms"].mean())
                row["pacing_mbps"] = float(data["pacing_rate_mbps"].mean()) if "pacing_rate_mbps" in data else None
        rows.append(row)
    df = pd.DataFrame(rows)
    total = df["x_mbps"].sum()
    df["share"] = df["x_mbps"] / total if total > 0 else float("nan")
    df["queue_delay_ms"] = df["srtt_ms"] - df["rtt_ms"]
    return df


_QUEUE_KEYS = ("q_mean_pkts", "q_p50_pkts", "q_p95_pkts", "q_max_pkts", "q_mean_delay_ms",
               "q_drop_rate", "q_samples", "c_eff_mbps", "stall_frac", "max_gap_ms", "loss_episodes")


def queue_stats(run: Run) -> dict[str, float]:
    lo, hi = run.cfg.steady_window()
    q = run.qdisc[run.qdisc["t"].between(lo, hi)] if not run.qdisc.empty else run.qdisc
    if len(q) < 2:
        return {k: float("nan") for k in _QUEUE_KEYS}
    pk = q["backlog_pkts"].astype(float)
    d_drops = float(q["drops"].iloc[-1] - q["drops"].iloc[0])
    d_sent = float(q["sent_pkts"].iloc[-1] - q["sent_pkts"].iloc[0])
    t = q["t"].to_numpy()
    dt = np.diff(t)
    # busy throughout: even with no arrivals the start backlog outlasts the interval
    busy = q["backlog_bytes"].to_numpy(dtype=float)[:-1] >= run.cfg.bw_mbps * 1e6 / 8 * dt
    sent = np.diff(q["sent_bytes"].to_numpy(dtype=float))
    drop_t = t[1:][np.diff(q["drops"].to_numpy()) > 0]
    episodes = 0 if len(drop_t) == 0 else 1 + int((np.diff(drop_t) > LOSS_EPISODE_GAP_S).sum())
    c_eff = (float(np.median(sent[busy] * 8 / dt[busy] / 1e6))
             if dt[busy].sum() >= C_EFF_MIN_BUSY_S else float("nan"))
    gap = dt > 5 * run.cfg.qdisc_interval_s
    return {
        "q_mean_pkts": float(pk.mean()), "q_p50_pkts": float(pk.quantile(0.5)),
        "q_p95_pkts": float(pk.quantile(0.95)), "q_max_pkts": float(pk.max()),
        "q_mean_delay_ms": float(q["backlog_bytes"].mean() * 8 / (run.cfg.bw_mbps * 1e6) * 1e3),
        "q_drop_rate": d_drops / (d_sent + d_drops) if d_sent + d_drops > 0 else float("nan"),
        "q_samples": float(len(q)),
        "c_eff_mbps": float(c_eff),
        "stall_frac": float(dt[gap].sum() / (t[-1] - t[0])),
        "max_gap_ms": float(dt.max() * 1e3),
        "loss_episodes": float(episodes),
    }


def rate_grid(run: Run, bin_s: float = 0.5) -> pd.DataFrame:
    """Receiver-side rate per flow on a common time grid (rows: bin end time, cols: flow)."""
    cols = {}
    for i, f in enumerate(run.flows):
        r = f["receiver"]
        if r.empty:
            continue
        key = np.round(r["t_end"].to_numpy() / bin_s).astype(int)
        rate = r["bytes"].to_numpy() * 8 / (r["t_end"] - r["t_start"]).to_numpy() / 1e6
        cols[i] = pd.Series(rate, index=key).groupby(level=0).mean()
    grid = pd.DataFrame(cols).sort_index()
    grid.index = grid.index * bin_s
    return grid.fillna(0.0)


def convergence_time(run: Run, steady_share: np.ndarray, tol: float = 0.1,
                     hold_s: float = 10.0, smooth_s: float = 5.0, bin_s: float = 0.5) -> float:
    grid = rate_grid(run, bin_s)
    if grid.shape[1] < 2:
        return float("nan")
    last_start = max(f.start_s for f in run.cfg.flows)
    smooth = grid.rolling(max(1, int(smooth_s / bin_s)), min_periods=1).mean()
    smooth = smooth[smooth.index >= last_start + smooth_s]
    total = smooth.sum(axis=1).replace(0, np.nan)
    shares = smooth.div(total, axis=0)
    dist = 0.5 * (shares - steady_share).abs().sum(axis=1)
    ok = (dist <= tol).to_numpy()
    hold = int(hold_s / bin_s)
    for k in range(len(ok) - hold):
        if ok[k: k + hold].all():
            return float(smooth.index[k] - last_start)
    return float("nan")


def window_drift(run: Run) -> float:
    """TV distance between per-flow shares in the first and second half of the window."""
    if run.cfg.n_flows < 2:
        return float("nan")
    lo, hi = run.cfg.steady_window()
    mid = (lo + hi) / 2
    halves = []
    for a, b in ((lo, mid), (mid, hi)):
        x = np.array([window_sum(f["receiver"], "bytes", a, b) for f in run.flows])
        halves.append(x / x.sum() if x.sum() > 0 else np.full_like(x, np.nan))
    return float(0.5 * np.abs(halves[0] - halves[1]).sum())


def rtt_qa(flows: pd.DataFrame) -> bool:
    """Every flow's path delay is what was configured.

    Per flow: TCP minrtt is not below the configured RTT, and either the pre-flight ping or
    TCP's own minrtt lands within tolerance of it. (Idle-VM ICMP occasionally reads several
    ms high while TCP on the same path sees the exact value; a flow that joins a standing
    queue may never see the bare path, so minrtt alone can't be the upper check.)
    """
    tol = np.maximum(QA_PING_TOL * flows["rtt_ms"], QA_PING_SLACK_MS)
    ping_ok = (flows["ping_min_ms"] - flows["rtt_ms"]).abs() <= tol
    if "minrtt_ms" not in flows:
        return bool(ping_ok.all())
    tcp_ok = (flows["minrtt_ms"] - flows["rtt_ms"]).abs() <= tol
    floor_ok = flows["minrtt_ms"] >= QA_MINRTT_FLOOR * flows["rtt_ms"]
    return bool((floor_ok & (ping_ok | tcp_ok)).all())


def run_summary(run: Run, flows: pd.DataFrame | None = None) -> dict[str, Any]:
    cfg = run.cfg
    flows = flow_table(run) if flows is None else flows
    x = flows["x_mbps"].to_numpy()
    qs = queue_stats(run)
    rtt_ok = rtt_qa(flows)
    return {
        "exp": cfg.exp, "run_id": run.run_id, "name": cfg.name, "rep": cfg.rep,
        "n_flows": cfg.n_flows, "ccs": "+".join(f.cc for f in cfg.flows),
        "rtts_ms": "/".join(f"{f.rtt_ms:g}" for f in cfg.flows),
        "bw_mbps": cfg.bw_mbps, "buffer_bdp": cfg.buffer_bdp, "buffer_pkts": cfg.buffer_pkts,
        "sum_x_mbps": float(x.sum()), "jain": jain(x),
        "eta": float(x.sum() / (cfg.bw_mbps * GOODPUT_FRACTION)),
        "eta_eff": float(x.sum() / (qs["c_eff_mbps"] * GOODPUT_FRACTION)),
        **qs,
        "rtt_ok": rtt_ok,
        "qa_ok": bool(rtt_ok and qs["stall_frac"] <= QA_STALL_FRAC),
        "converge_s": convergence_time(run, flows["share"].to_numpy()),
        "drift_tv": window_drift(run),
        "n_warnings": len(run.meta.get("warnings", [])),
    }
