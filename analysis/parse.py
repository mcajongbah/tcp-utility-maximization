"""Parse raw run directories (see tcpnum/runner.py for the layout) into tidy tables.

All times are seconds relative to the run's t0 (the moment flow 0 was due to start).

    python -m analysis.parse results/raw            # -> results/processed/{flows,runs}.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from tcpnum.config import CC_ALGOS, RunConfig

BOTTLENECK_HANDLE = "10:"
_STAMP = "@@ "

# --- iperf3 -----------------------------------------------------------------------


def parse_iperf3(data: dict[str, Any]) -> dict[str, Any]:
    """Sender + receiver interval tables from one iperf3 -J client output."""
    sender = []
    for iv in data.get("intervals", []):
        st = iv["streams"][0]
        sender.append({"t_start": st["start"], "t_end": st["end"], "bytes": st["bytes"],
                       "retransmits": st.get("retransmits", 0), "cwnd_bytes": st.get("snd_cwnd"),
                       "srtt_ms": st.get("rtt", float("nan")) / 1e3})
    receiver = []
    for iv in (data.get("server_output_json") or {}).get("intervals", []):
        s = iv["sum"]
        receiver.append({"t_start": s["start"], "t_end": s["end"], "bytes": s["bytes"]})
    end = data.get("end", {})
    return {
        "cc": end.get("sender_tcp_congestion"),
        "mss": data.get("start", {}).get("tcp_mss_default") or 1448,
        "sender": pd.DataFrame(sender, columns=["t_start", "t_end", "bytes", "retransmits", "cwnd_bytes", "srtt_ms"]),
        "receiver": pd.DataFrame(receiver, columns=["t_start", "t_end", "bytes"]),
        "error": data.get("error"),
    }


# --- ss -tinHO ----------------------------------------------------------------------

_ADDR = re.compile(r"(\S+):(\d+)\s+(\S+):(\d+)")
_CC = re.compile(r"\s(" + "|".join(CC_ALGOS) + r")\s")
_RATE = re.compile(r"\b(send|pacing_rate|delivery_rate)\s+([\d.]+)([KMG]?)bps")
_INT_KEYS = ("cwnd", "ssthresh", "bytes_sent", "bytes_retrans", "bytes_acked", "segs_out",
             "data_segs_out", "delivered", "lost", "unacked")
_UNIT = {"": 1.0, "K": 1e3, "M": 1e6, "G": 1e9}


def parse_ss_line(line: str) -> dict[str, Any] | None:
    m = _ADDR.search(line)
    if not m:
        return None
    row: dict[str, Any] = {"local_port": int(m.group(2)), "peer_port": int(m.group(4))}
    cc = _CC.search(line)
    row["cc"] = cc.group(1) if cc else None
    kv = dict(re.findall(r"\b(\w+):([^\s,()]+)", line[m.end():]))
    for key in _INT_KEYS:
        row[key] = int(kv[key]) if key in kv else None
    if "rtt" in kv:
        srtt, _, rttvar = kv["rtt"].partition("/")
        row["srtt_ms"], row["rttvar_ms"] = float(srtt), float(rttvar or "nan")
    row["minrtt_ms"] = float(kv["minrtt"]) if "minrtt" in kv else None
    retrans = re.search(r"\bretrans:(\d+)/(\d+)", line)
    row["retrans_total"] = int(retrans.group(2)) if retrans else 0
    for name, value, unit in _RATE.findall(line):
        row[f"{name}_mbps"] = float(value) * _UNIT[unit] / 1e6
    return row


def _stamped_blocks(text: str):
    """Yield (timestamp, body) for each '@@ <unix time>' sample in a monitor log."""
    for chunk in text.split(_STAMP)[1:]:
        head, _, body = chunk.partition("\n")
        try:
            yield float(head.strip()), body
        except ValueError:
            continue  # torn write when the monitor was killed


def parse_ss_log(text: str) -> pd.DataFrame:
    rows = []
    for ts, body in _stamped_blocks(text):
        for line in body.splitlines():
            row = parse_ss_line(line)
            if row:
                rows.append({"t": ts, **row})
    return pd.DataFrame(rows)


# --- tc -s -j qdisc ---------------------------------------------------------------------

_QDISC_COLS = ["t", "backlog_bytes", "backlog_pkts", "sent_bytes", "sent_pkts", "drops", "overlimits"]


def parse_qdisc_log(text: str, handle: str = BOTTLENECK_HANDLE) -> pd.DataFrame:
    rows = []
    for ts, body in _stamped_blocks(text):
        body = body.strip()
        if not body:
            continue
        try:
            qdiscs = json.loads(body)
        except json.JSONDecodeError:
            continue  # torn last sample
        for q in qdiscs:
            if q.get("handle") == handle:
                rows.append({"t": ts, "backlog_bytes": q.get("backlog", 0), "backlog_pkts": q.get("qlen", 0),
                             "sent_bytes": q.get("bytes", 0), "sent_pkts": q.get("packets", 0),
                             "drops": q.get("drops", 0), "overlimits": q.get("overlimits", 0)})
    return pd.DataFrame(rows, columns=_QDISC_COLS)


# --- run directory --------------------------------------------------------------------------


@dataclass
class Run:
    path: Path
    cfg: RunConfig
    meta: dict[str, Any]
    flows: list[dict[str, Any]]                   # parse_iperf3 output; interval times shifted to t0
    ss: pd.DataFrame = field(default_factory=pd.DataFrame)
    qdisc: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def run_id(self) -> str:
        return self.path.name


def load_run(run_dir: str | Path) -> Run:
    run_dir = Path(run_dir)
    cfg = RunConfig.from_dict(json.loads((run_dir / "config.json").read_text()))
    meta = json.loads((run_dir / "meta.json").read_text())
    t0 = meta["t0"]
    launch = meta.get("flow_launch_s") or [f.start_s for f in cfg.flows]

    flows = []
    for i in range(cfg.n_flows):
        f = parse_iperf3(json.loads((run_dir / f"flow_{i}.json").read_text()))
        for key in ("sender", "receiver"):
            f[key][["t_start", "t_end"]] += launch[i]
        flows.append(f)

    ss_frames = []
    for i in range(cfg.n_flows):
        path = run_dir / f"ss_{i}.log"
        if path.exists():
            df = parse_ss_log(path.read_text())
            if not df.empty:
                df["t"] -= t0
                df["flow"] = i
                ss_frames.append(df)
    ss = pd.concat(ss_frames, ignore_index=True) if ss_frames else pd.DataFrame()

    qdisc = pd.DataFrame(columns=_QDISC_COLS)
    if (run_dir / "qdisc.log").exists():
        qdisc = parse_qdisc_log((run_dir / "qdisc.log").read_text())
        qdisc["t"] -= t0
    return Run(run_dir, cfg, meta, flows, ss, qdisc)


def iter_runs(raw_root: str | Path):
    """Every completed run directory under raw_root (those with done.json)."""
    for done in sorted(Path(raw_root).glob("**/done.json")):
        yield done.parent


def build_tables(raw_root: str | Path, out_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    from analysis.metrics import flow_table, run_summary

    flow_rows, run_rows = [], []
    for run_dir in iter_runs(raw_root):
        try:
            run = load_run(run_dir)
            ft = flow_table(run)
            flow_rows.append(ft)
            run_rows.append(run_summary(run, ft))
        except Exception as exc:  # keep going; report at the end
            print(f"skipping {run_dir}: {exc!r}", file=sys.stderr)
    flows = pd.concat(flow_rows, ignore_index=True) if flow_rows else pd.DataFrame()
    runs = pd.DataFrame(run_rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flows.to_csv(out_dir / "flows.csv", index=False)
    runs.to_csv(out_dir / "runs.csv", index=False)
    return flows, runs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_root", nargs="?", default="results/raw")
    ap.add_argument("--out", default="results/processed")
    args = ap.parse_args(argv)
    flows, runs = build_tables(args.raw_root, args.out)
    print(f"{len(runs)} runs, {len(flows)} flow rows -> {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
