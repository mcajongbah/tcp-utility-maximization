#!/usr/bin/env bash
# Create the experiment VM on macOS with Lima (stock Ubuntu 24.04 kernel, which ships
# tcp_bbr / sch_netem / openvswitch; OrbStack's shared kernel has no BBR).
#
#   brew install lima           # once
#   bash env/create_vm_lima.sh  # creates + provisions VM "tcpnum"
#   limactl shell tcpnum        # then: cd <project> && sudo python3 -m tcpnum.cli ...
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VM=tcpnum

if ! limactl list -q 2>/dev/null | grep -qx "$VM"; then
  # Only the project folder is mounted, writable, at the same path as on the Mac.
  limactl start --name="$VM" --tty=false \
    --cpus=4 --memory=8 --disk=30 --vm-type=vz \
    --mount-only "$PROJECT_DIR:w" \
    template:ubuntu-24.04
else
  limactl start "$VM" --tty=false 2>/dev/null || true
fi

limactl shell --workdir "$PROJECT_DIR" "$VM" bash env/setup_vm.sh
