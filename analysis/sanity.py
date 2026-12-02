"""E0 acceptance checks: is the testbed trustworthy enough to run E1-E3?

    python -m analysis.sanity [results/raw/e0_sanity]
"""
from __future__ import annotations

import sys
from pathlib import Path

from analysis.metrics import QA_MINRTT_FLOOR, QA_PING_SLACK_MS, QA_PING_TOL, QA_STALL_FRAC, flow_table, run_summary
from analysis.parse import iter_runs, load_run

EXPECTED_FILES = ("config.json", "meta.json", "qdisc.log", "done.json")


def check_run(run_dir: Path) -> list[tuple[str, bool, str]]:
    run = load_run(run_dir)
    ft = flow_table(run)
    s = run_summary(run, ft)
    name, n = run.cfg.name, run.cfg.n_flows
    checks = []

    missing = [f for f in EXPECTED_FILES if not (run_dir / f).exists()]
    missing += [f"flow_{i}.json" for i in range(n) if not (run_dir / f"flow_{i}.json").exists()]
    missing += [f"ss_{i}.log" for i in range(n) if not (run_dir / f"ss_{i}.log").exists()]
    checks.append(("files present", not missing, ", ".join(missing) or "all"))
    checks.append(("cc used = configured", bool((ft["cc"] == ft["cc_used"]).all()),
                   "/".join(ft["cc_used"].astype(str))))
    ping_err = (ft["ping_min_ms"] - ft["rtt_ms"]).abs()
    checks.append((f"pre-flight ping within max({QA_PING_TOL:.0%}, {QA_PING_SLACK_MS:g} ms)",
                   bool((ping_err <= (QA_PING_TOL * ft["rtt_ms"]).clip(lower=QA_PING_SLACK_MS)).all()),
                   " ".join(f"{m:.1f}/{c:g}" for m, c in zip(ft["ping_min_ms"], ft["rtt_ms"])) + " ms"))
    checks.append((f"TCP minrtt >= {QA_MINRTT_FLOOR:.0%} of configured",
                   bool((ft["minrtt_ms"] >= QA_MINRTT_FLOOR * ft["rtt_ms"]).all()),
                   " ".join(f"{m:.1f}" for m in ft["minrtt_ms"]) + " ms"))
    checks.append(("queue never exceeds B", s["q_max_pkts"] <= run.cfg.buffer_pkts,
                   f"max {s['q_max_pkts']:.0f} / {run.cfg.buffer_pkts} pkts"))
    checks.append((f"VM stalls <= {QA_STALL_FRAC:.0%} of window", s["stall_frac"] <= QA_STALL_FRAC,
                   f"{s['stall_frac']:.1%} (max gap {s['max_gap_ms']:.0f} ms), c_eff {s['c_eff_mbps']:.1f} Mbps"))

    if name.startswith("single-") and name.endswith("-rtt20"):
        checks.append(("single flow saturates link (eta_eff >= 0.95)", s["eta_eff"] >= 0.95,
                       f"x = {s['sum_x_mbps']:.1f} Mbps, eta {s['eta']:.3f}, eta_eff {s['eta_eff']:.3f}"))
    if name == "single-cubic-rtt200":
        checks.append(("200 ms flow overflows buffer (not rwnd-limited)",
                       s["q_max_pkts"] >= run.cfg.buffer_pkts - 1 and s["q_drop_rate"] > 0,
                       f"q max {s['q_max_pkts']:.0f}, drop rate {s['q_drop_rate']:.2e}, x = {s['sum_x_mbps']:.1f} Mbps"))
    if name == "four-cubic-rtt20":
        checks.append(("equal RTTs -> Jain >= 0.95", s["jain"] >= 0.95,
                       f"J = {s['jain']:.4f}, x = " + " ".join(f"{x:.1f}" for x in ft["x_mbps"])))
    if name == "four-cubic-rtts":
        checks.append(("(info) RTT split", True,
                       "  ".join(f"{r:g}ms:{x:.1f}" for r, x in zip(ft["rtt_ms"], ft["x_mbps"]))
                       + f"  J = {s['jain']:.3f}"))
    return checks


def main(argv: list[str] | None = None) -> int:
    root = Path((argv or sys.argv[1:] or ["results/raw/e0_sanity"])[0])
    runs = list(iter_runs(root))
    if not runs:
        print(f"no completed runs under {root}")
        return 1
    failed = 0
    for run_dir in runs:
        print(run_dir.name)
        for label, ok, detail in check_run(run_dir):
            failed += not ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {label:48s} {detail}")
    print(f"\n{len(runs)} runs, {failed} failed checks")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
