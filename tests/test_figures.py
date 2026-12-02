"""Helpers behind the cross-run figures, and a smoke test that renders every figure."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.figures import (QUANTILES, explode_shares, main, no_equilibrium, pairing, pct_range,
                              queue_delay_quantiles, spread)
from tcpnum.config import FlowSpec, RunConfig

PROCESSED = Path(__file__).resolve().parents[1] / "results" / "processed"


def test_spread_keeps_order_gap_and_bounds():
    out = spread([0.50, 0.52, 0.10, 0.51], min_gap=0.05)
    assert np.argsort(out).tolist() == [2, 0, 3, 1]                 # original order is kept
    s = sorted(out)
    assert all(b - a >= 0.05 - 1e-12 for a, b in zip(s, s[1:]))
    top = spread([0.97, 0.98, 0.99], min_gap=0.05, hi=1.0)
    assert max(top) <= 1.0 and min(np.diff(sorted(top))) >= 0.05 - 1e-12
    assert spread([], 0.1) == []


def test_no_equilibrium_only_flags_loss_based_runs_with_few_episodes():
    runs = pd.DataFrame({"ccs": ["reno+reno", "bbr+bbr", "cubic+bbr", "reno+bbr", "cubic+cubic"],
                         "loss_episodes": [1, 0, 2, 9, 3]})
    assert no_equilibrium(runs).tolist() == [True, False, True, False, False]


def test_pairing_and_pct_range():
    assert pairing("cubic-vs-bbr-buf0.25") == "cubic-vs-bbr"
    assert pairing("reno-vs-reno-buf8") == "reno-vs-reno"
    assert pct_range(pd.Series([0.42, 0.49])) == "42%–49%"
    assert pct_range(pd.Series([0.981, 0.979])) == "98%"


def test_explode_shares_unpacks_one_row_per_flow():
    err = pd.DataFrame({"run_id": ["r"], "exp": ["e2_pairings"], "buffer_bdp": [4.0], "rtt_col": ["rtt_ms"],
                        "ccs": ["cubic+bbr"], "shares": ["0.560/0.440"], "shares_hat": ["0.010/0.990"],
                        "mixed": [True]})
    pts = explode_shares(err)
    assert pts[["cc", "share", "share_hat"]].values.tolist() == [["cubic", 0.56, 0.01], ["bbr", 0.44, 0.99]]


def test_queue_delay_quantiles_from_a_qdisc_log(tmp_path):
    cfg = RunConfig(exp="t", name="t", flows=(FlowSpec("cubic", 20.0),), duration_s=60, warmup_s=10)
    d = tmp_path / cfg.run_id
    d.mkdir()
    (d / "config.json").write_text(json.dumps({**cfg.to_dict(), "buffer_pkts": cfg.buffer_pkts}))
    t0 = 1_000_000.0
    (d / "meta.json").write_text(json.dumps({"t0": t0}))
    lines = []
    for k in range(60 * 50):                     # 20 ms samples; backlog cycles 0..99 packets
        lines.append(f"@@ {t0 + k * 0.02}\n" + json.dumps([{"kind": "pfifo", "handle": "10:", "bytes": 0,
                     "packets": 0, "drops": 0, "backlog": (k % 100) * 1514, "qlen": k % 100}]) + "\n")
    (d / "qdisc.log").write_text("".join(lines))
    q = queue_delay_quantiles(d)
    per_pkt_ms = 1514 * 8 / (cfg.bw_mbps * 1e6) * 1e3
    assert len(q) == len(QUANTILES)
    assert q[0] == pytest.approx(0) and q[-1] == pytest.approx(99 * per_pkt_ms)
    assert q[len(q) // 2] == pytest.approx(49.5 * per_pkt_ms, rel=0.03)
    assert np.all(np.diff(q) >= 0)


@pytest.mark.skipif(not (PROCESSED / "queue_quantiles.csv").exists(), reason="needs the processed batch tables")
def test_every_figure_renders_from_the_processed_tables(tmp_path):
    assert main(["--processed", str(PROCESSED), "--raw", str(PROCESSED.parent / "raw"), "--out", str(tmp_path)]) == 0
    stems = {p.stem for p in tmp_path.glob("*.png")}
    assert stems == {"fig1_pairings", "fig2_rtt_fairness", "fig3a_queue_distribution", "fig3b_queue_mean",
                     "fig4_price_response", "fig5_num_prediction", "fig6_fit_summary"}
    assert len(list(tmp_path.glob("*.pdf"))) == 7
