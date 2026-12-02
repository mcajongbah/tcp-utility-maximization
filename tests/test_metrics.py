import json

import numpy as np
import pandas as pd
import pytest

from analysis.metrics import GOODPUT_FRACTION, flow_table, jain, run_summary, window_sum
from analysis.parse import load_run
from tcpnum.config import FlowSpec, RunConfig


def test_jain_known_values():
    assert jain([25, 25, 25, 25]) == pytest.approx(1.0)
    assert jain([100, 0, 0, 0]) == pytest.approx(0.25)
    assert jain([30, 10]) == pytest.approx(40 ** 2 / (2 * (900 + 100)))
    assert np.isnan(jain([0, 0]))


def test_window_sum_weights_partial_overlap():
    df = pd.DataFrame({"t_start": [0.0, 1.0, 2.0], "t_end": [1.0, 2.0, 3.0], "bytes": [10.0, 20.0, 30.0]})
    assert window_sum(df, "bytes", 0.5, 2.5) == pytest.approx(5 + 20 + 15)
    assert window_sum(df, "bytes", 5, 6) == 0


def _write_run(tmp_path, rates_mbps, retrans_per_s, backlog_pkts=100):
    """A synthetic run directory: constant-rate flows, a constantly busy 100 Mbit queue."""
    cfg = RunConfig(exp="t", name="t", flows=tuple(FlowSpec("cubic", 10.0 * (i + 1), start_s=i)
                                                   for i in range(len(rates_mbps))),
                    duration_s=60, warmup_s=10)
    d = tmp_path / cfg.run_id
    d.mkdir()
    (d / "config.json").write_text(json.dumps({**cfg.to_dict(), "buffer_pkts": cfg.buffer_pkts}))
    t0 = 1_000_000.0
    (d / "meta.json").write_text(json.dumps({"t0": t0, "flow_launch_s": [f.start_s for f in cfg.flows],
                                             "ping": [], "warnings": []}))
    for i, (rate, flow) in enumerate(zip(rates_mbps, cfg.flows)):
        dur = cfg.duration_s - flow.start_s
        per_s = rate * 1e6 / 8
        sender = [{"streams": [{"start": k * 0.5, "end": (k + 1) * 0.5, "bytes": per_s / 2,
                                "retransmits": retrans_per_s / 2, "snd_cwnd": 100 * 1448,
                                "rtt": flow.rtt_ms * 1000}]} for k in range(dur * 2)]
        receiver = [{"sum": {"start": k, "end": k + 1, "bytes": per_s}} for k in range(dur)]
        (d / f"flow_{i}.json").write_text(json.dumps({
            "start": {"tcp_mss_default": 1448}, "intervals": sender,
            "end": {"sender_tcp_congestion": "cubic"}, "server_output_json": {"intervals": receiver}}))
    lines, sent = [], 0
    for k in range(0, 60 * 50):                      # 20 ms samples
        sent += int(100e6 / 8 * 0.02)
        lines.append(f"@@ {t0 + k * 0.02}\n" + json.dumps([{
            "kind": "pfifo", "handle": "10:", "bytes": sent, "packets": sent // 1514, "drops": k,
            "backlog": backlog_pkts * 1514, "qlen": backlog_pkts}]) + "\n")
    (d / "qdisc.log").write_text("".join(lines))
    return d


def test_flow_table_and_summary_on_synthetic_run(tmp_path):
    run = load_run(_write_run(tmp_path, rates_mbps=[60, 30], retrans_per_s=10, backlog_pkts=300))
    ft = flow_table(run)
    assert list(ft["x_mbps"].round(6)) == [60, 30]
    assert ft["share"].sum() == pytest.approx(1)
    segs_per_s = 60e6 / 8 / 1448
    assert ft.loc[0, "loss_rate"] == pytest.approx(10 / segs_per_s)

    s = run_summary(run, ft)
    assert s["jain"] == pytest.approx(jain([60, 30]))
    assert s["eta"] == pytest.approx(90 / (100 * GOODPUT_FRACTION))
    assert s["c_eff_mbps"] == pytest.approx(100, rel=1e-3)
    assert s["q_mean_pkts"] == 300 and s["q_max_pkts"] == 300
    assert s["q_mean_delay_ms"] == pytest.approx(300 * 1514 * 8 / 100e6 * 1e3)
    assert s["loss_episodes"] == 1                           # a drop every sample: one long episode
    assert s["stall_frac"] == 0
    assert s["converge_s"] == pytest.approx(5.0, abs=0.6)   # constant rates: first full smoothing window
    assert s["drift_tv"] == pytest.approx(0, abs=1e-9)       # constant rates: the split never moves


def test_c_eff_needs_a_queue_that_outlasts_the_sample_interval(tmp_path):
    # 100 pkts drain in 12 ms < the 20 ms sample interval: the link can't be shown busy
    s = run_summary(load_run(_write_run(tmp_path, rates_mbps=[50, 40], retrans_per_s=1, backlog_pkts=100)))
    assert np.isnan(s["c_eff_mbps"]) and np.isnan(s["eta_eff"])
