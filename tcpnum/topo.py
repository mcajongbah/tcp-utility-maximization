"""Dumbbell topology (Linux + Mininet, run as root).

    h1 ─[netem d1]─┐                                       ┌─ r1
    h2 ─[netem d2]─┼─ s1 ══[ htb rate C → pfifo B pkts ]══ s2 ─┼─ r2
    hN ─[netem dN]─┘        (the only rate limit / queue)       └─ rN

Flow i runs h_i → r_i. Data packets queue only at s1's egress toward s2 (htb shapes
to C; its pfifo child holds at most B packets and drops the overflow). Each flow's
propagation delay sits on its own h_i–s1 access link, in both directions: netem on
h_i's interface delays data, and netem on s1's port toward h_i delays ACKs. So
RTT_i ≈ 2·d_i.

Why the delay must come BEFORE the bottleneck: since Linux 5.18 an skb keeps its
socket ownership across veth/netns hops, so packets sitting in the bottleneck queue
still count against the sender's TCP Small Queues budget (~1 ms of data). The sender
then throttles itself, the buffer never fills and nothing is ever dropped. That
silently removes all loss-based behaviour. netem orphans skbs on enqueue, so a delay
on the sender's link releases them before they reach the bottleneck, which is how a
real NIC → network path behaves.

Netem never shares a qdisc with the shaper, so the bottleneck is a plain FIFO and tc's
backlog equals queue occupancy. Offloads (TSO/GSO/GRO) are disabled everywhere so the
shaper sees MTU-sized packets.
"""
from __future__ import annotations

import re
from typing import Any

from mininet.link import Link
from mininet.net import Mininet
from mininet.node import OVSBridge
from mininet.nodelib import LinuxBridge

from .config import RunConfig

NETEM_LIMIT_PKTS = 100_000  # far above any in-flight data (200 ms @ 100 Mbps ≈ 1.7k pkts)
BOTTLENECK_HANDLE = "10:"   # pfifo child of the htb class; the queue we monitor
# HTB's default burst (~rate/HZ) can't absorb timer wake-up latency in a VM: at 100 Mbit
# it delivered 90-96% of the rate with a never-empty queue; 15k gave 97-100%; 64k gives
# 99.3-100% (env/bench_shaper.py). Tokens only accumulate while the queue is EMPTY, so
# the only side effect is a ≤64 kB (5 ms) line-rate burst after an idle period.
HTB_BURST = "64k"
SWITCHES = {"ovsbr": OVSBridge, "lxbr": LinuxBridge}

_PING_RE = re.compile(r"= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms")


def node_run(node, cmd: str) -> str:
    """Run ``cmd`` on a Mininet node; raise if it exits non-zero."""
    out = node.cmd(f"{cmd}; echo __rc=$?")
    body, _, rc = out.rpartition("__rc=")
    if rc.strip() != "0":
        raise RuntimeError(f"{node.name}: `{cmd}` failed (rc={rc.strip()}): {body.strip()}")
    return body


class Dumbbell:
    def __init__(self, cfg: RunConfig, switch: str = "ovsbr") -> None:
        self.cfg = cfg
        self.net = Mininet(switch=SWITCHES[switch], controller=None, link=Link,
                           autoSetMacs=True, build=False, waitConnected=False)
        self.s1 = self.net.addSwitch("s1")
        self.s2 = self.net.addSwitch("s2")
        self.senders, self.receivers, self.access_links = [], [], []
        for i in range(1, cfg.n_flows + 1):
            h = self.net.addHost(f"h{i}")
            r = self.net.addHost(f"r{i}")
            self.access_links.append(self.net.addLink(h, self.s1))  # intf1 on h_i, intf2 on s1
            self.net.addLink(self.s2, r)
            self.senders.append(h)
            self.receivers.append(r)
        self.bottleneck_link = self.net.addLink(self.s1, self.s2)   # intf1 on s1

    @property
    def bottleneck_intf(self) -> str:
        return self.bottleneck_link.intf1.name

    def start(self) -> "Dumbbell":
        self.net.build()
        self.net.start()
        self.net.staticArp()
        self._disable_offloads()
        self._host_sysctls()
        self._configure_bottleneck()
        self._configure_delays()
        return self

    def stop(self) -> None:
        self.net.stop()

    # -- configuration -------------------------------------------------------------
    def _disable_offloads(self) -> None:
        for node in self.net.hosts + self.net.switches:
            for intf in node.intfList():
                if "-eth" in intf.name:
                    node.cmd(f"ethtool -K {intf.name} tso off gso off gro off lro off 2>/dev/null")

    def _host_sysctls(self) -> None:
        # Per-namespace TCP settings. Mininet's fixLimits() caps the root namespace at
        # 16 MB (new namespaces copy that), and tcp_no_metrics_save isn't inherited, so
        # set everything explicitly in every host and read it back.
        for h in self.net.hosts:
            node_run(h, "sysctl -qw net.ipv4.tcp_no_metrics_save=1 "
                        "net.ipv4.tcp_rmem='4096 131072 67108864' "
                        "net.ipv4.tcp_wmem='4096 16384 67108864'")
            got = h.cmd("sysctl -n net.ipv4.tcp_rmem net.ipv4.tcp_wmem net.ipv4.tcp_no_metrics_save").split()
            if got != ["4096", "131072", "67108864", "4096", "16384", "67108864", "1"]:
                raise RuntimeError(f"{h.name}: sysctls did not stick: {got}")

    def _configure_bottleneck(self) -> None:
        dev, rate, limit = self.bottleneck_intf, self.cfg.bw_mbps, self.cfg.buffer_pkts
        # r2q 1000 → quantum = rate/r2q = 12.5 kB at 100 Mbit (in HTB's sane range; no warning)
        node_run(self.s1, f"tc qdisc replace dev {dev} root handle 1: htb default 10 r2q 1000")
        node_run(self.s1, f"tc class add dev {dev} parent 1: classid 1:10 htb rate {rate}mbit "
                          f"ceil {rate}mbit burst {HTB_BURST} cburst {HTB_BURST}")
        node_run(self.s1, f"tc qdisc add dev {dev} parent 1:10 handle {BOTTLENECK_HANDLE} pfifo limit {limit}")

    def _configure_delays(self) -> None:
        for flow, link in zip(self.cfg.flows, self.access_links):
            one_way = flow.rtt_ms / 2
            for intf in (link.intf1, link.intf2):  # h_i → s1 (data) and s1 → h_i (ACKs)
                node_run(intf.node, f"tc qdisc replace dev {intf.name} root "
                                    f"netem delay {one_way}ms limit {NETEM_LIMIT_PKTS}")

    # -- checks ----------------------------------------------------------------------
    def ping_check(self, count: int = 10) -> list[dict[str, Any]]:
        """Measured RTT per flow path before any traffic (queue empty)."""
        results = []
        for i, (h, r, flow) in enumerate(zip(self.senders, self.receivers, self.cfg.flows)):
            out = h.cmd(f"ping -c {count} -i 0.1 -q {r.IP()}")
            m = _PING_RE.search(out)
            if not m:
                raise RuntimeError(f"ping h{i + 1} -> r{i + 1} failed: {out.strip()}")
            mn, avg, mx, _ = map(float, m.groups())
            results.append({"flow": i, "configured_ms": flow.rtt_ms,
                            "min_ms": mn, "avg_ms": avg, "max_ms": mx})
        return results

    def tc_snapshot(self) -> dict[str, str]:
        snap = {self.bottleneck_intf: self.s1.cmd(f"tc -d qdisc show dev {self.bottleneck_intf}")}
        for link in self.access_links:
            for intf in (link.intf1, link.intf2):
                snap[intf.name] = intf.node.cmd(f"tc qdisc show dev {intf.name}")
        return snap
