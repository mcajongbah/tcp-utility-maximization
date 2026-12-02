#!/usr/bin/env bash
# Provision an Ubuntu 24.04 VM (Lima, Multipass, or any stock-kernel Ubuntu) for the
# TCP utility experiments, then self-check it. Safe to re-run.
#
#   bash env/setup_vm.sh            # install + configure + self-check
#   bash env/setup_vm.sh --check    # self-check only
set -uo pipefail

CHECK_ONLY=0
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=1

MODULES=(tcp_bbr sch_netem sch_htb openvswitch)
SYSCTL_FILE=/etc/sysctl.d/90-tcpnum.conf
MODULES_FILE=/etc/modules-load.d/tcpnum.conf

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { printf '  [ OK ] %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*"; FAILS=$((FAILS + 1)); }
FAILS=0
# has NEEDLE CMD...: run CMD to completion, then search its output. (Piping into
# `grep -q` under pipefail is flaky: grep exits early and CMD dies of SIGPIPE.)
has() { local needle=$1 out; shift; out=$("$@" 2>&1); [[ "$out" == *"$needle"* ]]; }

if [[ $CHECK_ONLY -eq 0 ]]; then
  say "Installing packages"
  sudo apt-get update -y
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    mininet openvswitch-switch iperf3 ethtool iproute2 iputils-ping bridge-utils git \
    python3-yaml python3-numpy python3-pandas python3-scipy python3-matplotlib python3-pytest

  say "Loading kernel modules"
  for m in "${MODULES[@]}"; do
    if ! sudo modprobe "$m" 2>/dev/null; then
      echo "  $m not in base modules; installing linux-modules-extra-$(uname -r)"
      sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "linux-modules-extra-$(uname -r)" || true
      sudo modprobe "$m" || true
    fi
  done
  printf '%s\n' "${MODULES[@]}" | sudo tee "$MODULES_FILE" >/dev/null

  say "Writing sysctls to $SYSCTL_FILE"
  # Large socket buffers so a 200 ms x 100 Mbps BDP (2.5 MB) plus deep bottleneck
  # buffers is never receive-window limited. No cached ssthresh between runs.
  sudo tee "$SYSCTL_FILE" >/dev/null <<'EOF'
net.core.rmem_max = 67108864
net.core.wmem_max = 67108864
net.ipv4.tcp_rmem = 4096 131072 67108864
net.ipv4.tcp_wmem = 4096 16384 67108864
net.ipv4.tcp_no_metrics_save = 1
EOF
  sudo sysctl -q --system

  say "Starting Open vSwitch"
  sudo systemctl enable --now openvswitch-switch >/dev/null 2>&1 || true
fi

say "Self-check"
echo "  kernel: $(uname -r)"

cc=$(cat /proc/sys/net/ipv4/tcp_available_congestion_control)
for a in reno cubic bbr; do
  [[ " $cc " == *" $a "* ]] && ok "congestion control '$a' available" || bad "congestion control '$a' missing (have: $cc)"
done

has '--congestion' iperf3 --help && ok "iperf3 supports -C/--congestion ($(iperf3 --version | head -1))" \
  || bad "iperf3 lacks --congestion"

# qdisc check on a throwaway veth pair inside a throwaway namespace
NS=tcpnum-selfcheck
sudo ip netns del "$NS" 2>/dev/null || true
sudo ip netns add "$NS"
sudo ip -n "$NS" link add vc0 type veth peer name vc1
if sudo ip netns exec "$NS" tc qdisc add dev vc0 root handle 1: htb default 10 r2q 1000 \
   && sudo ip netns exec "$NS" tc class add dev vc0 parent 1: classid 1:10 htb rate 100mbit \
   && sudo ip netns exec "$NS" tc qdisc add dev vc0 parent 1:10 handle 10: pfifo limit 833; then
  ok "htb + pfifo qdisc"
else
  bad "htb + pfifo qdisc"
fi
sudo ip netns exec "$NS" tc qdisc add dev vc1 root netem delay 10ms limit 100000 \
  && ok "netem qdisc" || bad "netem qdisc"
has '"backlog"' sudo ip netns exec "$NS" tc -s -j qdisc show dev vc0 \
  && ok "tc JSON stats (tc -s -j)" || bad "tc JSON stats"
sudo ip netns del "$NS"

ss -tinHO >/dev/null 2>&1 && ok "ss supports -tinHO" || bad "ss lacks -H/-O"
[[ -n "${EPOCHREALTIME:-}" ]] && ok "bash EPOCHREALTIME" || bad "bash too old for EPOCHREALTIME"

[[ "$(sysctl -n net.ipv4.tcp_no_metrics_save)" == "1" ]] && ok "tcp_no_metrics_save=1" || bad "tcp_no_metrics_save not set"
# Mininet's fixLimits() rewrites the root namespace's tcp_rmem/wmem (16 MB max) every time it
# starts, so the runner sets 64 MB inside each host namespace; only the global caps matter here.
[[ "$(sysctl -n net.core.rmem_max)" -ge 33554432 && "$(sysctl -n net.core.wmem_max)" -ge 33554432 ]] \
  && ok "net.core.{r,w}mem_max >= 32 MB" || bad "net.core.{r,w}mem_max too small"

sudo mn -c >/dev/null 2>&1
if has 'Results: 0% dropped' sudo mn --switch ovsbr --test pingall; then
  ok "mininet pingall (ovsbr)"
elif has 'Results: 0% dropped' sudo mn --switch lxbr --test pingall; then
  ok "mininet pingall (lxbr only: run experiments with --switch lxbr)"
else
  bad "mininet pingall with ovsbr and lxbr"
fi
sudo mn -c >/dev/null 2>&1

python3 -c "import mininet, yaml, numpy, pandas" 2>/dev/null && ok "python3 imports (mininet, yaml, numpy, pandas)" \
  || bad "python3 imports"

echo
if [[ $FAILS -eq 0 ]]; then
  echo "All checks passed."
else
  echo "$FAILS check(s) failed."
  exit 1
fi
