# What utility function does real TCP maximize?

Emulate Reno, CUBIC and BBR flows sharing one bottleneck (Mininet + Linux `tc`), measure
the bandwidth split, and fit the α-fair utility that best explains it.

**Research framing.** With symmetric utilities on one link, every α gives the equal split
C/N, so α can't be read off a baseline. We use two levers on the same dumbbell:

1. **RTT split:** x_i ∝ RTT_i^-γ identifies γ = k/α for weights w_i = RTT_i^-k.
2. **Price response:** Low's duality model gives x_i = (w_i/p_i)^(1/α), with p_i the
   loss rate. Varying the number of flows and the buffer size changes p, and
   regressing `log x = c − (1/α)·log p − γ·log RTT` gives α.

Theory says Reno ≈ (α=2, γ=1) and CUBIC ≈ (α=4/3, γ≈¼), reverting to Reno-like at small
BDP. BBRv1 is loss-insensitive, so the NUM model should fail for it.

## Layout

```
env/setup_vm.sh         provision + self-check the Ubuntu VM (re-run with --check)
env/create_vm_lima.sh   create the VM on macOS with Lima
env/bench_shaper.py     bottleneck-shaper accuracy benchmark
tcpnum/                 emulation side (Linux, root): config, topo, monitors, runner, cli
analysis/               pure Python: parse, metrics, sanity, qa, num, fit, plots (per run), figures,
                        figures_short, tables
experiments/*.yaml      E0 sanity, E1 RTT fairness, E2 pairings, E3 price response
tests/                  pytest; runs on the Mac
results/raw/            one directory per run (gitignored); results/processed, results/figures
```

## Environment

OrbStack's shared kernel has no `tcp_bbr`, so experiments run in a stock Ubuntu 24.04
VM (kernel 6.8, BBRv1):

```bash
brew install lima
bash env/create_vm_lima.sh        # 4 vCPU / 8 GB; mounts this folder at the same path; runs setup_vm.sh
limactl shell tcpnum bash env/setup_vm.sh --check
```

## Running experiments (inside the VM, from the project folder)

```bash
limactl shell --workdir "$PWD" tcpnum      # or prefix each command with this
python3 -m tcpnum.cli list experiments/e1_rtt.yaml -v
sudo python3 -m tcpnum.cli run experiments/e0_sanity.yaml
sudo python3 -m tcpnum.cli run experiments/e1_rtt.yaml experiments/e2_pairings.yaml experiments/e3_price.yaml
```

- Batches are **resumable**: finished runs (`done.json`) are skipped, and interrupted
  ones are redone.
- Failures go to `results/raw/<exp>/failures.log` and the batch continues.
- Use `--only <substr>...` to filter runs and `--limit N` to cap how many run.
- For overnight batches, run from the Mac with
  `caffeinate -i limactl shell --workdir "$PWD" tcpnum sudo python3 -m tcpnum.cli run ...`
  so the Mac doesn't idle-sleep.

## Analysis (on the Mac)

```bash
python -m pytest -q tests
python -m analysis.sanity results/raw/e0_sanity          # E0 acceptance checks
python -m analysis.qa results/raw                        # per-run QA + steady-state flags
python -m analysis.parse results/raw                     # -> results/processed/{flows,runs}.csv
python -m analysis.fit                                   # -> fit_rtt.csv, fit_price.csv, num_errors.csv
python -m analysis.figures                               # -> results/figures/summary/fig*.{png,pdf}
python -m analysis.figures_short                         # -> results/figures/short (compact versions)
python -m analysis.plots runs results/raw/e0_sanity --out results/figures/e0_sanity
```

The summary figures (`analysis.figures`):

| Figure | Shows |
|---|---|
| `fig1_pairings` | rate split and Jain index for each pairing × buffer (E2) |
| `fig2_rtt_fairness` | rate ratio and Jain index, 10 ms vs 10–200 ms (E1) |
| `fig3a_queue_distribution` | queue percentiles per algorithm and buffer (E2) |
| `fig3b_queue_mean` | mean queue occupancy for every pairing (E2) |
| `fig4_price_response` | rate vs loss rate with the fitted demand curve, per algorithm |
| `fig5_num_prediction` | NUM-predicted vs measured shares (measured- and configured-RTT fits) |
| `fig6_fit_summary` | α and γ with 95% CIs for every specification, against theory |

`fig3a` reads the raw qdisc logs once and caches quantiles in
`results/processed/queue_quantiles.csv`; delete that file after re-parsing.

## Testbed design notes (things that silently break this kind of experiment)

- **Delay goes before the bottleneck.** Since Linux 5.18 an skb keeps its socket
  ownership across veth/netns, so packets queued at the emulated bottleneck count
  against the sender's TCP Small Queues budget. With delay placed after the
  bottleneck, the sender throttled itself to a ~25-packet queue with zero loss.
  Netem on the sender's link orphans skbs and fixes this (`tcpnum/topo.py`).
- **Bottleneck = htb (64 kB burst) → pfifo of B packets.** Netem never shares that
  qdisc, so tc's backlog is the queue. With a smaller burst, HTB under-delivered
  (90–96%) in the VM.
- **Logs are staged on the VM's own disk.** Writing monitor logs straight to the
  shared Mac folder (virtiofs) blocked the samplers for up to ~770 ms at a time, which
  looked like the VM freezing. Each run now writes to `/var/tmp/tcpnum-staging` and is
  moved to `results/raw` when it finishes. As a guard, every run still records the
  bottleneck's measured service rate `c_eff_mbps` and `stall_frac` (the share of the
  window with no queue samples). Runs above 5% are retried automatically (up to 3
  attempts) and otherwise fail QA (`qa_ok`).
- **Leave the Mac idle during a batch.** In the pilot, runs overlapping with Python jobs
  and file writes on the Mac had 1.7–3.8% stalled time (gaps up to 0.85 s); runs with
  the Mac idle had 0–0.3%.
- **Deep buffers and loss-based TCP.** With B ≥ ~4 BDP, one Reno sawtooth takes longer
  than a run, so the split is frozen at slow-start exit and no loss occurs in the
  window. `analysis.qa` flags runs with fewer than 3 loss episodes (`fewloss`), and the
  fits leave them out.
- **Monitors are fork-light** (bash `read -t` instead of `sleep`) because sampling
  overhead disturbs the shaper.
- **Mininet's `fixLimits()`** lowers the root namespace's `tcp_rmem` to 16 MB every
  time it starts. The runner sets 64 MB inside each host namespace and verifies it.
- **Header overhead.** Goodput can't exceed C × 1448/1514 = 95.6 Mbps; η is
  normalised by that figure.
