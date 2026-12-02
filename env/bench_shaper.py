"""Shaper accuracy benchmark: how close does the bottleneck get to its nominal rate?

    sudo python3 env/bench_shaper.py [seconds] [variant,variant...]

Runs one saturating CUBIC flow (20 ms RTT, 833-pkt FIFO) through the dumbbell for each
bottleneck variant, with and without the ss/qdisc monitors, and reports the shaper's
measured L2 output rate (from tc counters) and the fraction of samples with an empty
queue. A correct shaper with a never-empty queue should report ~100 Mbps.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mininet.clean import cleanup          # noqa: E402
from mininet.log import setLogLevel        # noqa: E402

from tcpnum import topo as topo_mod        # noqa: E402
from tcpnum.config import FlowSpec, RunConfig  # noqa: E402
from tcpnum.monitors import start_qdisc_monitor, start_ss_monitor  # noqa: E402

VARIANTS = {
    "topo":        None,   # whatever tcpnum/topo.py configures (what experiments use)
    "htb-default": ["htb default 10 r2q 1000", "htb rate 100mbit ceil 100mbit"],
    "htb-15k":     ["htb default 10 r2q 1000", "htb rate 100mbit ceil 100mbit burst 15k cburst 15k"],
    "htb-64k":     ["htb default 10 r2q 1000", "htb rate 100mbit ceil 100mbit burst 64k cburst 64k"],
    "tbf-32k":     None,
}


def counters(dev: str) -> tuple[float, int]:
    out = subprocess.run(["tc", "-s", "-j", "qdisc", "show", "dev", dev], capture_output=True, text=True).stdout
    for q in json.loads(out):
        if q.get("handle") == "10:":
            return time.time(), q["bytes"]
    raise RuntimeError(out)


def configure(t: topo_mod.Dumbbell, variant: str, limit: int) -> None:
    dev, s1 = t.bottleneck_intf, t.s1
    if variant == "topo":
        return
    topo_mod.node_run(s1, f"tc qdisc del dev {dev} root 2>/dev/null; true")
    if variant.startswith("tbf"):
        topo_mod.node_run(s1, f"tc qdisc add dev {dev} root handle 1: tbf rate 100mbit burst 32k latency 1000ms")
        topo_mod.node_run(s1, f"tc qdisc add dev {dev} parent 1:1 handle 10: pfifo limit {limit}")
    else:
        root, cls = VARIANTS[variant]
        topo_mod.node_run(s1, f"tc qdisc add dev {dev} root handle 1: {root}")
        topo_mod.node_run(s1, f"tc class add dev {dev} parent 1: classid 1:10 {cls}")
        topo_mod.node_run(s1, f"tc qdisc add dev {dev} parent 1:10 handle 10: pfifo limit {limit}")


def bench(variant: str, monitors: bool, seconds: int) -> str:
    cfg = RunConfig(exp="bench", name="bench", flows=(FlowSpec("cubic", 20.0),), duration_s=60, warmup_s=10)
    t = topo_mod.Dumbbell(cfg).start()
    mons = []
    try:
        configure(t, variant, cfg.buffer_pkts)
        h, r = t.senders[0], t.receivers[0]
        r.cmd("iperf3 -s -1 -D -p 5201")
        time.sleep(0.5)
        tmp = Path(tempfile.mkdtemp())
        if monitors:
            mons = [start_qdisc_monitor(t.bottleneck_intf, 0.02, tmp / "q.log"),
                    start_ss_monitor(h, 5201, 0.1, tmp / "s.log")]
        client = h.popen(["iperf3", "-c", r.IP(), "-p", "5201", "-t", str(seconds + 5), "-C", "cubic", "-J"],
                         stdout=subprocess.DEVNULL)
        time.sleep(5)                       # past slow start
        t1, b1 = counters(t.bottleneck_intf)
        empty = 0
        n = 0
        end = time.time() + seconds
        while time.time() < end:
            out = subprocess.run(["tc", "-j", "-s", "qdisc", "show", "dev", t.bottleneck_intf],
                                 capture_output=True, text=True).stdout
            q = [x for x in json.loads(out) if x.get("handle") == "10:"][0]
            empty += q["qlen"] == 0
            n += 1
            time.sleep(0.05)
        t2, b2 = counters(t.bottleneck_intf)
        client.wait()
        load = open("/proc/loadavg").read().split()[0]
        return (f"{variant:12s} monitors={'on ' if monitors else 'off'} "
                f"L2 rate {(b2 - b1) * 8 / (t2 - t1) / 1e6:6.2f} Mbps  "
                f"queue empty {empty / max(n, 1):5.1%}  load1 {load}")
    finally:
        for m in mons:
            m.stop()
        t.stop()


if __name__ == "__main__":
    setLogLevel("warning")
    secs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    cleanup()
    for v in (sys.argv[2].split(",") if len(sys.argv) > 2 else VARIANTS):
        for mon in (False, True):
            print(bench(v, mon, secs), flush=True)
