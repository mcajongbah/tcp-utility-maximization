"""Run one emulation and write its raw run directory.

Layout of ``results/raw/<exp>/<run_id>/`` (the contract with ``analysis.parse``):

    config.json        RunConfig.to_dict() + buffer_pkts
    meta.json          t0, per-flow launch offsets, ping check, tc snapshot, host info, warnings
    flow_<i>.json      iperf3 -J client output (with --get-server-output: receiver intervals)
    ss_<i>.log         ss -tinHO samples on sender i (``@@ <unix time>`` separators)
    qdisc.log          tc -s -j qdisc samples on the bottleneck port
    done.json          written last; its presence marks the run complete (resumable batches)
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .config import RunConfig
from .monitors import start_qdisc_monitor, start_ss_monitor
from .topo import Dumbbell

BASE_PORT = 5201
DONE_FILE = "done.json"
REPO_ROOT = Path(__file__).resolve().parent.parent
# Pre-flight only: ICMP on an idle VM pays vCPU wake-up latency (often +1-2 ms), so the
# authoritative RTT check is TCP's minrtt in analysis (metrics.QA_RTT_TOL).
PING_TOLERANCE, PING_SLACK_MS = 0.10, 3.0
# The macOS host occasionally pauses the whole VM (both samplers go silent together).
# A run that spends more than this fraction of its steady-state window inside sampler
# gaps longer than 5x the sampling interval is redone (see cli.MAX_ATTEMPTS).
MAX_STALL_FRAC = 0.05
# Logs are written to VM-local disk during the run and moved to results/ afterwards, so
# the samplers never block on writes to the host-mounted folder mid-experiment.
STAGING_ROOT = Path("/var/tmp/tcpnum-staging")


def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:  # metadata only; never fail a run over it
        return f"<unavailable: {exc}>"


def host_meta() -> dict[str, Any]:
    git = ["git", "-c", "safe.directory=*", "-C", str(REPO_ROOT)]
    return {
        "kernel": platform.release(),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "iperf3": _sh(["iperf3", "--version"]).splitlines()[0:1],
        "cc_available": _sh(["sysctl", "-n", "net.ipv4.tcp_available_congestion_control"]),
        "tcp_rmem": _sh(["sysctl", "-n", "net.ipv4.tcp_rmem"]),
        "tcp_wmem": _sh(["sysctl", "-n", "net.ipv4.tcp_wmem"]),
        "git_commit": _sh(git + ["rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_sh(git + ["status", "--porcelain"])),
    }


def _wait_listening(host, port: int, timeout_s: float = 5.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if host.cmd(f"ss -ltnH 'sport = :{port}'").strip():
            return
        time.sleep(0.05)
    raise RuntimeError(f"iperf3 server on {host.name}:{port} did not start")


def _validate(cfg: RunConfig, out: Path) -> None:
    """Raise if any flow's output is missing, errored, or used the wrong algorithm."""
    for i, flow in enumerate(cfg.flows):
        path = out / f"flow_{i}.json"
        if not path.exists():
            raise RuntimeError(f"missing {path.name}")
        data = json.loads(path.read_text())
        if data.get("error"):
            raise RuntimeError(f"iperf3 flow {i}: {data['error']}")
        used = data.get("end", {}).get("sender_tcp_congestion")
        if used != flow.cc:
            raise RuntimeError(f"flow {i}: asked for {flow.cc}, iperf3 used {used}")
        if not data.get("server_output_json"):
            raise RuntimeError(f"flow {i}: no receiver-side output (--get-server-output)")


def _publish(stage: Path, final: Path) -> None:
    """Move a staged run directory into results/ (done.json is written after this)."""
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(stage, final, dirs_exist_ok=True)
    shutil.rmtree(stage, ignore_errors=True)


def stall_fraction(qdisc_log: Path, t0: float, cfg: RunConfig) -> float:
    """Fraction of the steady-state window spent in qdisc-sampler gaps > 5x its interval."""
    lo, hi = cfg.steady_window()
    ts = []
    for line in qdisc_log.read_text().splitlines():
        if line.startswith("@@ "):
            try:
                t = float(line[3:]) - t0
            except ValueError:
                continue
            if lo <= t <= hi:
                ts.append(t)
    if len(ts) < 2:
        return 1.0
    gaps = [b - a for a, b in zip(ts, ts[1:]) if b - a > 5 * cfg.qdisc_interval_s]
    return sum(gaps) / (ts[-1] - ts[0])


def run_one(cfg: RunConfig, results_root: Path, switch: str = "ovsbr",
            log: Callable[[str], None] = print, final_attempt: bool = True) -> tuple[str, Path]:
    """Returns ("ok" | "skipped" | "stalled", run_dir). "stalled" (only when not
    final_attempt) leaves no done.json, so the caller can simply call again."""
    final = Path(results_root) / cfg.exp / cfg.run_id
    if (final / DONE_FILE).exists():
        return "skipped", final
    out = STAGING_ROOT / cfg.exp / cfg.run_id   # everything below writes here first
    for d in (final, out):                       # leftovers of an interrupted run: redo it
        if d.exists():
            shutil.rmtree(d)
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({**cfg.to_dict(), "buffer_pkts": cfg.buffer_pkts}, indent=2))

    meta: dict[str, Any] = {"host": host_meta(), "started_at": time.time()}
    warnings: list[str] = []
    topo = Dumbbell(cfg, switch)
    monitors, procs = [], []
    try:
        topo.start()
        meta["bottleneck_intf"] = topo.bottleneck_intf
        meta["tc"] = topo.tc_snapshot()
        meta["ping"] = topo.ping_check()
        for p in meta["ping"]:
            err = abs(p["min_ms"] - p["configured_ms"])
            if err > max(PING_TOLERANCE * p["configured_ms"], PING_SLACK_MS):
                warnings.append(f"flow {p['flow']}: ping min {p['min_ms']} ms vs configured {p['configured_ms']} ms")

        for i, r in enumerate(topo.receivers):
            # -J on the server too: only then does --get-server-output embed receiver JSON
            procs.append(r.popen(["iperf3", "-s", "-1", "-J", "-p", str(BASE_PORT + i)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for i, r in enumerate(topo.receivers):
            _wait_listening(r, BASE_PORT + i)

        monitors.append(start_qdisc_monitor(topo.bottleneck_intf, cfg.qdisc_interval_s, out / "qdisc.log"))
        for i, h in enumerate(topo.senders):
            monitors.append(start_ss_monitor(h, BASE_PORT + i, cfg.ss_interval_s, out / f"ss_{i}.log"))
        time.sleep(1.0)                    # a second of idle baseline in the logs

        t0 = time.time()
        meta["t0"] = t0
        launch = [None] * cfg.n_flows
        clients = []
        for i in sorted(range(cfg.n_flows), key=lambda k: cfg.flows[k].start_s):
            flow, h, r = cfg.flows[i], topo.senders[i], topo.receivers[i]
            delay = t0 + flow.start_s - time.time()
            if delay > 0:
                time.sleep(delay)
            errlog = open(out / f"flow_{i}.stderr", "w")
            cmd = ["iperf3", "-c", r.IP(), "-p", str(BASE_PORT + i),
                   "-t", str(cfg.duration_s - flow.start_s), "-C", flow.cc,
                   "-i", str(cfg.iperf_interval_s), "-J", "--get-server-output",
                   "--logfile", str(out / f"flow_{i}.json")]
            proc = h.popen(cmd, stdout=errlog, stderr=subprocess.STDOUT)
            procs.append(proc)
            clients.append((i, proc, errlog))
            launch[i] = time.time() - t0
        meta["flow_launch_s"] = launch
        log(f"    flows launched; running {cfg.duration_s} s")

        deadline = t0 + cfg.duration_s + 60
        rcs = {}
        for i, proc, errlog in clients:
            try:
                rcs[i] = proc.wait(timeout=max(1.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()
                rcs[i] = "timeout"
            errlog.close()
            if (out / f"flow_{i}.stderr").stat().st_size == 0:
                (out / f"flow_{i}.stderr").unlink()
        meta["client_rc"] = rcs
        meta["ended_at"] = time.time()
        time.sleep(0.5)
        for m in monitors:
            m.stop()
        monitors = []

        _validate(cfg, out)
        meta["stall_frac"] = stall = stall_fraction(out / "qdisc.log", t0, cfg)
        if stall > MAX_STALL_FRAC:
            if not final_attempt:
                meta["warnings"] = warnings
                (out / "meta.json").write_text(json.dumps(meta, indent=2))
                _publish(out, final)
                log(f"    VM stalled for {stall:.1%} of the window; will retry")
                return "stalled", final
            warnings.append(f"VM stalled for {stall:.1%} of the steady-state window (kept after retries)")
        meta["warnings"] = warnings
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        _publish(out, final)
        (final / DONE_FILE).write_text(json.dumps({"status": "ok", "warnings": warnings,
                                                   "finished_at": time.time()}, indent=2))
        return "ok", final
    except BaseException as exc:
        meta["error"] = repr(exc)
        meta["warnings"] = warnings
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        _publish(out, final)
        raise
    finally:
        for m in monitors:
            m.stop()
        for p in procs:
            if p.poll() is None:
                p.kill()
        topo.stop()
