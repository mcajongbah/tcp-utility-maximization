"""Batch QA: one line per completed run, with flags for anything that makes a run unusable
or suggests the steady-state window starts too early.

    python -m analysis.qa results/raw            # every experiment
    python -m analysis.qa results/raw/e1_rtt     # one experiment

Hard flags (the run should not be used as is):
    rtt     pre-flight ping or TCP minrtt disagrees with the configured RTT
    stall   more than QA_STALL_FRAC of the window inside sampler gaps
Window flags (the split was still moving inside the window):
    late    shares reached their steady value only after the window had started
    noconv  shares never settled within tolerance (multi-flow runs only)
    drift   first-half vs second-half share vectors differ by more than DRIFT_TOL
    fewloss a loss-based algorithm (reno, cubic) saw fewer than MIN_LOSS_EPISODES congestion
            events in the window, so it is not at its AIMD equilibrium (deep-buffer Reno:
            one sawtooth can outlast the run). Such runs are left out of the α fits.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from analysis.metrics import QA_STALL_FRAC, flow_table, run_summary
from analysis.parse import iter_runs, load_run

DRIFT_TOL = 0.10
MIN_LOSS_EPISODES = 3
LOSS_BASED = {"reno", "cubic"}
HARD_FLAGS = {"rtt", "stall"}


def run_flags(s: dict, warmup_s: float) -> list[str]:
    flags = []
    if not s["rtt_ok"]:
        flags.append("rtt")
    if s["stall_frac"] > QA_STALL_FRAC:
        flags.append("stall")
    if s["n_flows"] >= 2:
        if math.isnan(s["converge_s"]):
            flags.append("noconv")
        elif s["converge_s"] > warmup_s:
            flags.append("late")
        if s["drift_tv"] > DRIFT_TOL:
            flags.append("drift")
    if LOSS_BASED & set(s["ccs"].split("+")) and s["loss_episodes"] < MIN_LOSS_EPISODES:
        flags.append("fewloss")
    return flags


def _fmt(v: float, spec: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-".rjust(int(spec.split(".")[0]))
    return format(v, spec)


def main(argv: list[str] | None = None) -> int:
    root = Path((argv or sys.argv[1:] or ["results/raw"])[0])
    runs = sorted(iter_runs(root), key=lambda d: (d.parent.name, d.name))
    if not runs:
        print(f"no completed runs under {root}")
        return 1
    head = (f"{'run':44s} {'n':>2s} {'B':>5s} {'Σx':>6s} {'η_eff':>6s} {'J':>6s} {'conv':>5s} "
            f"{'drift':>6s} {'q/B':>5s} {'drop':>8s} {'ep':>4s} {'stall':>6s} {'c_eff':>6s}  flags")
    print(head)
    print("-" * len(head))
    n_hard = n_window = 0
    for run_dir in runs:
        run = load_run(run_dir)
        s = run_summary(run, flow_table(run))
        flags = run_flags(s, run.cfg.warmup_s)
        n_hard += bool(HARD_FLAGS & set(flags))
        n_window += bool(set(flags) - HARD_FLAGS)
        print(f"{run.cfg.exp[:6] + '/' + run.cfg.name + '-r' + str(run.cfg.rep):44s} {s['n_flows']:2d} "
              f"{s['buffer_pkts']:5d} {s['sum_x_mbps']:6.1f} {_fmt(s['eta_eff'], '6.3f')} "
              f"{_fmt(s['jain'], '6.3f')} {_fmt(s['converge_s'], '5.0f')} {_fmt(s['drift_tv'], '6.3f')} "
              f"{s['q_mean_pkts'] / s['buffer_pkts']:5.2f} {_fmt(s['q_drop_rate'], '8.1e')} {s['loss_episodes']:4.0f} "
              f"{s['stall_frac']:6.1%} {_fmt(s['c_eff_mbps'], '6.1f')}  {' '.join(flags)}")
    print(f"\n{len(runs)} runs: {n_hard} with hard QA flags, {n_window} with window flags "
          f"(drift tol {DRIFT_TOL}, conv = s after last flow start vs warm-up)")
    return 1 if n_hard else 0


if __name__ == "__main__":
    sys.exit(main())
