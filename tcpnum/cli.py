"""Command line entry point.

    python3 -m tcpnum.cli list experiments/e1_rtt.yaml          # runs, done/pending, time estimate
    sudo python3 -m tcpnum.cli run experiments/e0_sanity.yaml   # run everything not yet done
    sudo python3 -m tcpnum.cli run experiments/*.yaml --only bbr --limit 3
    sudo python3 -m tcpnum.cli clean                            # mn -c after a crash

Batches are resumable: completed runs (done.json present) are skipped, and a partial
run directory is wiped and redone. Order is shuffled with a fixed seed so systematic
drift (thermal, background load) doesn't line up with any one factor.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import random
import sys
import time
import traceback
from pathlib import Path

from .config import RunConfig, load_matrix

DONE_FILE = "done.json"      # keep in sync with runner.DONE_FILE (runner imports Mininet)
OVERHEAD_S = 7               # topology setup + ping + teardown per run (pilot: 5 s, 11 s with 8 flows)
MAX_ATTEMPTS = 3             # runs disturbed by VM stalls are redone up to this many times


def _log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def _select(args) -> list[RunConfig]:
    runs: list[RunConfig] = []
    for path in args.matrix:
        runs += load_matrix(path)
    if args.only:
        runs = [r for r in runs if all(tok in r.run_id for tok in args.only)]
    return runs


def _is_done(r: RunConfig, root: Path) -> bool:
    return (root / r.exp / r.run_id / DONE_FILE).exists()


def cmd_list(args) -> int:
    root = Path(args.results)
    runs = _select(args)
    pending = [r for r in runs if not _is_done(r, root)]
    for r in runs if args.verbose else []:
        flows = " ".join(f"{f.cc}@{f.rtt_ms:g}ms" for f in r.flows)
        print(f"{'done' if _is_done(r, root) else '    '}  {r.run_id:45s} B={r.buffer_pkts:5d}p  {flows}")
    hours = sum(r.duration_s + OVERHEAD_S for r in pending) / 3600
    print(f"{len(runs)} runs, {len(runs) - len(pending)} done, {len(pending)} pending (~{hours:.1f} h)")
    return 0


def cmd_run(args) -> int:
    if os.geteuid() != 0:
        sys.exit("run needs root (Mininet): use sudo python3 -m tcpnum.cli run ...")
    from mininet.clean import cleanup
    from mininet.log import setLogLevel
    from .runner import run_one

    setLogLevel("warning")
    root = Path(args.results)
    runs = [r for r in _select(args) if not _is_done(r, root)]
    if not args.no_shuffle:
        random.Random(args.seed).shuffle(runs)
    if args.limit:
        runs = runs[: args.limit]
    _log(f"{len(runs)} runs to do")
    cleanup()

    failures, started = 0, time.time()
    for k, cfg in enumerate(runs, 1):
        eta = ""
        if k > 1:
            per_run = (time.time() - started) / (k - 1)
            eta = f", ETA {dt.datetime.now() + dt.timedelta(seconds=per_run * (len(runs) - k + 1)):%a %H:%M}"
        _log(f"[{k}/{len(runs)}{eta}] {cfg.exp}/{cfg.run_id}")
        try:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                status, out = run_one(cfg, root, switch=args.switch, log=_log,
                                      final_attempt=attempt == MAX_ATTEMPTS)
                if status != "stalled":
                    break
            _log(f"    {status} (attempt {attempt}): {out}")
        except KeyboardInterrupt:
            _log("interrupted; cleaning up")
            cleanup()
            return 130
        except Exception:
            failures += 1
            tb = traceback.format_exc()
            _log(f"    FAILED:\n{tb}")
            fail_log = root / cfg.exp / "failures.log"
            fail_log.parent.mkdir(parents=True, exist_ok=True)
            with open(fail_log, "a") as fh:
                fh.write(f"{dt.datetime.now().isoformat()} {cfg.run_id}\n{tb}\n")
            cleanup()
    _log(f"finished: {len(runs) - failures} ok, {failures} failed")
    return 1 if failures else 0


def cmd_clean(_args) -> int:
    from mininet.clean import cleanup

    cleanup()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tcpnum")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "list"):
        p = sub.add_parser(name)
        p.add_argument("matrix", nargs="+", help="experiment YAML file(s)")
        p.add_argument("--results", default="results/raw")
        p.add_argument("--only", nargs="*", default=[], help="keep runs whose id contains ALL these substrings")
        if name == "run":
            p.add_argument("--switch", default="ovsbr", choices=["ovsbr", "lxbr"])
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--no-shuffle", action="store_true")
        else:
            p.add_argument("-v", "--verbose", action="store_true")
    sub.add_parser("clean")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "list": cmd_list, "clean": cmd_clean}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
