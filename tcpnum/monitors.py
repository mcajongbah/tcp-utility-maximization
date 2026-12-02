"""Background samplers that write raw text logs, parsed later by ``analysis.parse``.

Each sample is a ``@@ <unix time>`` line followed by the tool's output, so timestamps
share the clock the runner uses for ``t0`` (time.time()). The samplers are plain bash
loops in their own process group, so they don't compete with the runner for the GIL
and are easy to kill.
"""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

# `read -t` on a pipe nobody writes to is a fork-free sleep. Forking `sleep` (plus the
# sampler itself) ~100x/s measurably disturbed the bottleneck shaper's timers in the VM
# (see env/bench_shaper.py), so each sample costs exactly one fork.
_PRELUDE = 'export LC_ALL=C; exec {nap}<> <(:); '

SS_LOOP = _PRELUDE + ('while :; do echo "@@ $EPOCHREALTIME"; '
                      'ss -tinHO "( dport = :{port} )"; read -t {interval} -u $nap; done')
QDISC_LOOP = _PRELUDE + ('while :; do echo "@@ $EPOCHREALTIME"; '
                         'tc -s -j qdisc show dev {dev}; echo; read -t {interval} -u $nap; done')


class Monitor:
    def __init__(self, proc: subprocess.Popen, fh) -> None:
        self.proc, self.fh = proc, fh

    def stop(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=3)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        finally:
            self.fh.close()


def start_ss_monitor(host, port: int, interval_s: float, path: Path) -> Monitor:
    """Sample TCP_INFO (``ss -tin``) for connections from ``host`` to server ``port``."""
    fh = open(path, "w")
    script = SS_LOOP.replace("{port}", str(port)).replace("{interval}", str(interval_s))
    # mnexec -d (Mininet's default for popen) calls setsid, so the pid is a group leader.
    proc = host.popen(["bash", "-c", script], stdout=fh, stderr=subprocess.STDOUT)
    return Monitor(proc, fh)


def start_qdisc_monitor(dev: str, interval_s: float, path: Path) -> Monitor:
    """Sample bottleneck qdisc stats (JSON) in the root namespace, where switch ports live."""
    fh = open(path, "w")
    script = QDISC_LOOP.replace("{dev}", dev).replace("{interval}", str(interval_s))
    proc = subprocess.Popen(["bash", "-c", script], stdout=fh, stderr=subprocess.STDOUT,
                            start_new_session=True)
    return Monitor(proc, fh)
