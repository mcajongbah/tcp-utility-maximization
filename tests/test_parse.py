import json

import pytest

from analysis.parse import parse_iperf3, parse_qdisc_log, parse_ss_line, parse_ss_log

# Real `ss -tinHO` lines from the testbed (control connection + a BBR data connection).
SS_CONTROL = ("ESTAB 0      171    10.0.0.1:47070 10.0.0.2:5201 cubic wscale:11,11 rto:221 "
              "rtt:20.538/7.78 ato:40 mss:1448 pmtu:1500 rcvmss:536 advmss:1448 cwnd:10 bytes_sent:208 "
              "bytes_acked:38 bytes_received:1 segs_out:6 segs_in:3 data_segs_out:3 data_segs_in:1 "
              "send 5640277bps lastsnd:12 lastrcv:13 lastack:13 pacing_rate 11280552bps "
              "delivery_rate 570440bps delivered:2 app_limited")
SS_BBR = ("ESTAB 0      3058944 10.0.0.1:41234 10.0.0.2:5201 bbr wscale:14,14 rto:224 rtt:22.105/0.311 "
          "mss:1448 pmtu:1500 rcvmss:536 advmss:1448 cwnd:180 ssthresh:174 bytes_sent:1520000000 "
          "bytes_retrans:1448000 bytes_acked:1517000000 segs_out:1050000 segs_in:520000 "
          "data_segs_out:1049990 bbr:(bw:95.4Mbps,mrtt:20.01,pacing_gain:1.25,cwnd_gain:2) "
          "send 94.3Mbps lastsnd:4 pacing_rate 113Mbps delivery_rate 95.1Mbps delivered:1047000 "
          "busy:60000ms unacked:200 retrans:0/1000 lost:3 notsent:2768000 minrtt:20.012")


def test_ss_line_fields():
    row = parse_ss_line(SS_BBR)
    assert row["cc"] == "bbr" and row["local_port"] == 41234 and row["peer_port"] == 5201
    assert row["cwnd"] == 180 and row["data_segs_out"] == 1049990 and row["lost"] == 3
    assert row["srtt_ms"] == pytest.approx(22.105) and row["minrtt_ms"] == pytest.approx(20.012)
    assert row["retrans_total"] == 1000
    assert row["pacing_rate_mbps"] == pytest.approx(113) and row["delivery_rate_mbps"] == pytest.approx(95.1)


def test_ss_line_plain_bps_units_and_missing_fields():
    row = parse_ss_line(SS_CONTROL)
    assert row["send_mbps"] == pytest.approx(5.640277)
    assert row["retrans_total"] == 0 and row["minrtt_ms"] is None and row["ssthresh"] is None
    assert parse_ss_line("@@ 123.4") is None


def test_ss_log_with_empty_and_torn_samples():
    log = f"@@ 100.0\n@@ 100.1\n{SS_CONTROL}\n{SS_BBR}\n@@ 100.2\n{SS_BBR}\n@@ 100."
    df = parse_ss_log(log)
    assert list(df["t"]) == [100.1, 100.1, 100.2]
    assert list(df["local_port"]) == [47070, 41234, 41234]


QDISC_SAMPLE = json.dumps([
    {"kind": "htb", "handle": "1:", "root": True, "bytes": 9999, "packets": 9, "drops": 0,
     "overlimits": 5, "requeues": 0, "backlog": 3028, "qlen": 2},
    {"kind": "pfifo", "handle": "10:", "parent": "1:10", "options": {"limit": 833}, "bytes": 1514000,
     "packets": 1000, "drops": 7, "overlimits": 0, "requeues": 0, "backlog": 3028, "qlen": 2},
])


def test_qdisc_log_picks_bottleneck_child_and_skips_torn_json():
    log = f"@@ 5.0\n{QDISC_SAMPLE}\n\n@@ 5.02\n{QDISC_SAMPLE}\n\n@@ 5.04\n[{{\"kind\": \"pf"
    df = parse_qdisc_log(log)
    assert len(df) == 2
    row = df.iloc[0]
    assert (row.backlog_pkts, row.backlog_bytes, row.drops, row.sent_pkts) == (2, 3028, 7, 1000)


def test_iperf3_sender_and_receiver_intervals():
    data = {
        "start": {"tcp_mss_default": 1448},
        "intervals": [{"streams": [{"start": 0, "end": 0.5, "bytes": 6_250_000, "retransmits": 3,
                                    "snd_cwnd": 289600, "rtt": 21500}]}],
        "end": {"sender_tcp_congestion": "cubic"},
        "server_output_json": {"intervals": [{"sum": {"start": 0, "end": 1.0, "bytes": 12_000_000}}]},
    }
    f = parse_iperf3(data)
    assert f["cc"] == "cubic" and f["mss"] == 1448 and f["error"] is None
    assert f["sender"].iloc[0].srtt_ms == pytest.approx(21.5)
    assert f["receiver"].iloc[0].bytes == 12_000_000
