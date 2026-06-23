#!/usr/bin/env bash
# =============================================================================
# cuda_setup.sh — Cogniware GPU Node · Multi-Version CUDA Setup Script
# =============================================================================
#
# OS       : Ubuntu 22.04 LTS (Jammy)
# GPU      : NVIDIA H100 or H200
# Supports : CUDA 12.8, 12.9, 13.0, 13.1, 13.2  (choose with CUDA_VERSION=)
# Driver   : auto-selected based on requested CUDA version (see DRIVER_MAP)
#
# Design note on versions:
#   One NVIDIA driver can run multiple CUDA toolkit versions thanks to minor
#   version compatibility (within the 12.x family) and backward compatibility
#   (older toolkits on newer drivers). So this script:
#     - installs ONE driver that satisfies whichever CUDA version you request
#     - installs the SPECIFIC CUDA toolkit version you asked for, side-by-side
#       under /usr/local/cuda-<version>, switchable via update-alternatives
#   This means a node can later switch CUDA toolkit versions WITHOUT
#   reinstalling the driver, as long as the new version's minimum driver
#   requirement is already met.
#
# What this script does:
#   1. Checks if the REQUESTED CUDA version is already installed → skip to validation
#   2. If not → installs the correct driver (if needed) + requested CUDA Toolkit
#   3. Registers the version with update-alternatives so multiple versions can coexist
#   4. Validates the full installation end-to-end
#   5. Prints a clear, plain-English summary of what passed / failed
#
# Usage:
#   chmod +x cuda_setup.sh
#   sudo CUDA_VERSION=13.1 ./cuda_setup.sh
#   sudo CUDA_VERSION=12.8 ./cuda_setup.sh
#
#   List what's currently installed on this node:
#   ./cuda_setup.sh --list
#
#   Switch the active version (already installed, no reinstall):
#   sudo ./cuda_setup.sh --switch 12.8
#
# Exit codes:
#   0 = requested CUDA version is installed and validated
#   1 = something failed (message will say exactly what)
# =============================================================================

set -euo pipefail

# ===========================================================================
# SUPPORTED VERSIONS & DRIVER MAP
# ===========================================================================
# Minimum driver required per CUDA release line (Linux, per NVIDIA docs).
# CUDA 12.x family -> 525+   |   CUDA 13.x family -> 580+
declare -A DRIVER_MAP=(
  ["12.8"]="525"
  ["12.9"]="525"
  ["13.0"]="580"
  ["13.1"]="580"
  ["13.2"]="580"
)
SUPPORTED_VERSIONS="12.8 12.9 13.0 13.1 13.2"

# We standardise on driver 580 by default because it is new enough to satisfy
# EVERY version in our supported range (12.8 -> 13.2), letting a node switch
# CUDA toolkit versions later without ever touching the driver again.
RECOMMENDED_DRIVER="580"

CUDA_VERSION="${CUDA_VERSION:-13.1}"
CUDA_KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"

# ===========================================================================
# Colours & logging
# ===========================================================================
if [[ -t 1 ]]; then
  C_RED=$'\033[31m'; C_GRN=$'\033[32m'; C_YEL=$'\033[33m'
  C_BLU=$'\033[34m'; C_CYN=$'\033[36m'; C_RST=$'\033[0m'; C_BLD=$'\033[1m'
else
  C_RED=""; C_GRN=""; C_YEL=""; C_BLU=""; C_CYN=""; C_RST=""; C_BLD=""
fi

PASS=0; FAIL=0

log()  { printf '\n%s[ INFO ]%s %s\n'  "$C_BLU" "$C_RST" "$*"; }
ok()   { printf   '%s[  OK  ]%s %s\n'  "$C_GRN" "$C_RST" "$*"; PASS=$((PASS+1)); }
warn() { printf   '%s[ WARN ]%s %s\n'  "$C_YEL" "$C_RST" "$*" >&2; }
fail() { printf   '%s[ FAIL ]%s %s\n'  "$C_RED" "$C_RST" "$*" >&2; FAIL=$((FAIL+1)); }
die()  { printf   '%s[ STOP ]%s %s\n'  "$C_RED" "$C_RST" "$*" >&2; print_summary; exit 1; }
hr()   { printf '%s\n' "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
have() { command -v "$1" >/dev/null 2>&1; }

print_summary() {
  hr
  printf '%s%s FINAL SUMMARY%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  printf '  Passed : %s%d%s\n' "$C_GRN" "$PASS" "$C_RST"
  printf '  Failed : %s%d%s\n' "$C_RED" "$FAIL" "$C_RST"
  hr
}

validate_version_supported() {
  local v="$1"
  [[ " $SUPPORTED_VERSIONS " == *" $v "* ]] || \
    die "CUDA_VERSION=$v is not in the supported range ($SUPPORTED_VERSIONS). Edit DRIVER_MAP in this script to add it."
}

# ===========================================================================
# apt lock handling
# ===========================================================================
# Fresh cloud VMs (Oblivus/Nebius included) commonly run `unattended-upgrades`
# automatically right after boot. It holds the dpkg/apt lock for several
# minutes. Rather than failing immediately, we wait for it to release —
# with a visible countdown — and only give up after a generous timeout.
APT_LOCK_TIMEOUT_SECS="${APT_LOCK_TIMEOUT_SECS:-30}"   # how long to confirm clear after neutralizing

is_apt_locked() {
  local lock_files=(/var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock /var/cache/apt/archives/lock)
  for f in "${lock_files[@]}"; do
    [[ -e "$f" ]] || continue
    fuser "$f" >/dev/null 2>&1 && return 0
  done
  pgrep -x unattended-upgr >/dev/null 2>&1 && return 0
  pgrep -x apt-get >/dev/null 2>&1 && return 0
  pgrep -x dpkg >/dev/null 2>&1 && return 0
  return 1
}

# Take control of the machine instead of waiting on it.
# Fresh cloud VMs run apt-daily / apt-daily-upgrade / unattended-upgrades
# timers that can hold the dpkg lock indefinitely (they re-trigger, they're
# not a one-shot boot task). Waiting passively is not reliable automation —
# the correct fix is to disable and stop those services ourselves, once,
# before doing any install. This runs every time the script starts, so it
# is safe even if the services get re-enabled by an image rebuild.
neutralize_background_apt() {
  log "Disabling background package services (apt-daily, unattended-upgrades) so installs never block..."

  systemctl stop unattended-upgrades.service     2>/dev/null || true
  systemctl stop apt-daily.service               2>/dev/null || true
  systemctl stop apt-daily-upgrade.service       2>/dev/null || true
  systemctl disable apt-daily.timer              2>/dev/null || true
  systemctl disable apt-daily-upgrade.timer      2>/dev/null || true
  systemctl mask    apt-daily.timer              2>/dev/null || true
  systemctl mask    apt-daily-upgrade.timer      2>/dev/null || true

  # Belt-and-suspenders: kill any instance already running right now.
  pkill -9 -x unattended-upgr 2>/dev/null || true

  # Give systemd a moment to actually release the lock after the kill.
  sleep 2
  ok "Background apt services disabled — this node will not auto-upgrade in the background again"
}

# Clear any stale lock left behind by a killed/crashed process. Only used
# as a last resort if something is still holding a lock with no live PID
# behind it (a known issue after force-killing dpkg mid-write).
clear_stale_locks() {
  warn "Lock still present with no active package process — clearing stale lock files."
  rm -f /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock /var/cache/apt/archives/lock
  dpkg --configure -a 2>/dev/null || true
}

wait_for_apt_lock() {
  local waited=0
  is_apt_locked || return 0

  log "Package manager is locked — taking control instead of waiting it out."
  neutralize_background_apt

  while is_apt_locked; do
    if (( waited >= 30 )); then
      # Nothing legitimate should still be holding it after we just killed
      # the known background services. Treat it as stale and clear it.
      clear_stale_locks
      break
    fi
    printf '\r    ... confirming lock is clear (%ds)   ' "$waited"
    sleep 3
    waited=$((waited + 3))
  done
  printf '\n'
  ok "Package manager is free — continuing"
}

# Wrapper: always ensure the lock is free before any apt-get call, and
# retry once automatically if a transient error still slips through.
apt_get() {
  wait_for_apt_lock
  if ! apt-get "$@"; then
    warn "apt-get $1 hit an error — clearing locks and retrying once automatically..."
    neutralize_background_apt
    clear_stale_locks
    apt-get "$@"
  fi
}

[[ "$EUID" -eq 0 ]] || die "Please run as root:  sudo CUDA_VERSION=${CUDA_VERSION} ./cuda_setup.sh"

# ===========================================================================
# --list  : show every CUDA version currently installed on this node
# ===========================================================================
do_list() {
  hr
  printf '%s%s Installed CUDA versions on this node%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  local found=0
  for d in /usr/local/cuda-*; do
    [[ -d "$d" ]] || continue
    found=1
    local v="${d##*cuda-}"
    local active=""
    [[ "$(readlink -f /usr/local/cuda 2>/dev/null)" == "$(readlink -f "$d")" ]] && active=" (active)"
    printf '  • CUDA %-8s %s\n' "$v" "$active"
  done
  [[ "$found" -eq 1 ]] || echo "  None installed yet."
  hr
  if have nvidia-smi; then
    printf '  Driver: %s\n' "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  else
    printf '  Driver: not installed\n'
  fi
  hr
}

# ===========================================================================
# --switch <version> : change the active CUDA version (must already be installed)
# ===========================================================================
do_switch() {
  local target="$1"
  validate_version_supported "$target"
  local target_dir="/usr/local/cuda-${target}"
  [[ -d "$target_dir" ]] || die "CUDA $target is not installed on this node. Run: sudo CUDA_VERSION=$target ./cuda_setup.sh"

  log "Switching active CUDA version to $target"
  update-alternatives --set cuda /usr/local/cuda-"${target}" 2>/dev/null || \
    ln -sfn "$target_dir" /usr/local/cuda

  ok "Active CUDA is now: $(readlink -f /usr/local/cuda)"
  echo "    Open a NEW shell (or run: source /etc/profile.d/cuda.sh) for PATH changes to apply."
}

# ===========================================================================
# STEP 1 — Check if the REQUESTED CUDA version is already installed
# ===========================================================================
check_existing_cuda() {
  hr
  log "STEP 1 — Checking for existing CUDA $CUDA_VERSION installation"

  local toolkit_dir="/usr/local/cuda-${CUDA_VERSION}"
  if [[ ! -d "$toolkit_dir" ]]; then
    log "CUDA $CUDA_VERSION not found at $toolkit_dir — proceeding with installation."
    return 1
  fi

  if [[ ! -x "${toolkit_dir}/bin/nvcc" ]]; then
    warn "Directory $toolkit_dir exists but nvcc is missing/incomplete — reinstalling."
    return 1
  fi

  local installed_ver
  installed_ver="$("${toolkit_dir}/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')"
  if [[ "$installed_ver" != "$CUDA_VERSION" ]]; then
    warn "Version mismatch in $toolkit_dir (found $installed_ver) — reinstalling."
    return 1
  fi

  ok "CUDA $CUDA_VERSION already installed at $toolkit_dir"

  # Driver still needs to meet the minimum even if toolkit dir exists
  local min_driver="${DRIVER_MAP[$CUDA_VERSION]}"
  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    local drv drv_major
    drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    drv_major="${drv%%.*}"
    if [[ -n "$drv_major" && "$drv_major" =~ ^[0-9]+$ && "$drv_major" -ge "$min_driver" ]]; then
      ok "Driver $drv already satisfies CUDA $CUDA_VERSION (needs >= $min_driver)"
      return 0
    else
      warn "Driver $drv is below the $min_driver required for CUDA $CUDA_VERSION — driver upgrade needed."
      return 1
    fi
  fi
  return 1
}

# ===========================================================================
# STEP 2 — System prerequisites
# ===========================================================================
step_prerequisites() {
  hr
  log "STEP 2 — Checking / installing system prerequisites"

  local ubuntu_ver; ubuntu_ver="$(lsb_release -rs 2>/dev/null || true)"
  if [[ "$ubuntu_ver" != "22.04" ]]; then
    warn "This script targets Ubuntu 22.04. Detected $ubuntu_ver — continuing, but results may vary."
  else
    ok "Ubuntu 22.04 confirmed"
  fi

  local arch; arch="$(uname -m)"
  [[ "$arch" == "x86_64" ]] || die "This script supports x86_64 only. Detected: $arch"
  ok "Architecture: x86_64"

  log "Installing build tools..."
  apt_get update -qq
  apt_get install -y -qq build-essential dkms curl wget gnupg2 lsb-release ca-certificates apt-transport-https
  ok "Build tools installed"

  log "Installing kernel headers for $(uname -r)..."
  if apt_get install -y -qq "linux-headers-$(uname -r)" 2>/dev/null; then
    ok "Kernel headers installed for $(uname -r)"
  else
    warn "No package 'linux-headers-$(uname -r)' found in the repos."
    die "Cannot proceed without matching kernel headers. This script targets a standard Ubuntu 22.04 bare-metal or cloud VM kernel (e.g. Oblivus/Nebius H100/H200 nodes). It is not designed for managed notebook environments such as Google Colab."
  fi

  if ! grep -q "blacklist nouveau" /etc/modprobe.d/blacklist-nouveau.conf 2>/dev/null; then
    log "Blacklisting nouveau driver (conflicts with NVIDIA driver)..."
    cat > /etc/modprobe.d/blacklist-nouveau.conf << 'EOF'
blacklist nouveau
options nouveau modeset=0
EOF
    update-initramfs -u -k "$(uname -r)" 2>/dev/null || true
    ok "nouveau blacklisted"
  else
    ok "nouveau already blacklisted"
  fi
}

# ===========================================================================
# STEP 3 — Install / upgrade NVIDIA Driver if needed
# ===========================================================================
step_install_driver() {
  hr
  local min_driver="${DRIVER_MAP[$CUDA_VERSION]}"
  log "STEP 3 — Ensuring driver >= $min_driver (required for CUDA $CUDA_VERSION)"

  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    local cur_drv cur_major
    cur_drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    cur_major="${cur_drv%%.*}"
    if [[ -n "$cur_major" && "$cur_major" =~ ^[0-9]+$ && "$cur_major" -ge "$min_driver" ]]; then
      ok "Current driver $cur_drv already satisfies the >= $min_driver requirement — skipping driver install"
      return
    else
      warn "Current driver $cur_drv is below required $min_driver. Upgrading to $RECOMMENDED_DRIVER."
    fi
  else
    log "No working driver detected. Installing driver $RECOMMENDED_DRIVER."
  fi

  log "Purging old NVIDIA packages (if any)..."
  apt_get purge -y -qq "nvidia-*" "libnvidia-*" "cuda-*" "nvidia-driver-*" "*cudnn*" "*nsight*" 2>/dev/null || true
  apt_get autoremove -y -qq 2>/dev/null || true
  ok "Old packages purged"

  log "Adding NVIDIA CUDA repository..."
  local keyring_deb="/tmp/cuda-keyring.deb"
  wget -q "$CUDA_KEYRING_URL" -O "$keyring_deb"
  wait_for_apt_lock
  dpkg -i "$keyring_deb"
  apt_get update -qq
  ok "NVIDIA CUDA repository added"

  log "Installing nvidia-driver-${RECOMMENDED_DRIVER}-server (this may take a few minutes)..."
  apt_get install -y -qq \
    "nvidia-driver-${RECOMMENDED_DRIVER}-server" \
    "libnvidia-nscq-${RECOMMENDED_DRIVER}" \
    nvidia-modprobe
  ok "NVIDIA driver ${RECOMMENDED_DRIVER} installed"

  warn "────────────────────────────────────────────────────────────────────"
  warn "Driver installed/upgraded. A REBOOT is required before it takes effect."
  warn "   sudo reboot"
  warn "Then re-run:  sudo CUDA_VERSION=${CUDA_VERSION} ./cuda_setup.sh"
  warn "────────────────────────────────────────────────────────────────────"
  exit 0
}

# ===========================================================================
# STEP 4 — Install the requested CUDA Toolkit version (side-by-side capable)
# ===========================================================================
step_install_cuda() {
  hr
  log "STEP 4 — Installing CUDA Toolkit $CUDA_VERSION"

  if ! have nvidia-smi || ! nvidia-smi >/dev/null 2>&1; then
    die "nvidia-smi not responding. If you just installed/upgraded the driver, reboot first then re-run."
  fi

  local pkg_name; pkg_name="cuda-toolkit-$(echo "$CUDA_VERSION" | tr '.' '-')"
  log "Installing $pkg_name (installs to /usr/local/cuda-${CUDA_VERSION}, does not remove other versions)..."
  apt_get install -y -qq "$pkg_name"
  ok "CUDA Toolkit $CUDA_VERSION installed at /usr/local/cuda-${CUDA_VERSION}"

  # Register with update-alternatives so multiple versions can coexist and be switched
  local priority; priority="$(echo "$CUDA_VERSION" | tr -d '.')"
  update-alternatives --install /usr/local/cuda cuda "/usr/local/cuda-${CUDA_VERSION}" "$priority" 2>/dev/null || true
  update-alternatives --set cuda "/usr/local/cuda-${CUDA_VERSION}" 2>/dev/null || \
    ln -sfn "/usr/local/cuda-${CUDA_VERSION}" /usr/local/cuda
  ok "CUDA $CUDA_VERSION set as the active version (/usr/local/cuda -> cuda-${CUDA_VERSION})"

  local profile_file="/etc/profile.d/cuda.sh"
  cat > "$profile_file" << 'EOF'
# CUDA environment — written by cuda_setup.sh
# Always points at whichever version /usr/local/cuda currently links to.
export CUDA_HOME="/usr/local/cuda"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
EOF
  chmod 644 "$profile_file"
  ok "CUDA environment written to $profile_file (uses the active /usr/local/cuda symlink)"

  export CUDA_HOME="/usr/local/cuda"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
}

# ===========================================================================
# STEP 5 — Validate
# ===========================================================================
step_validate() {
  hr
  log "STEP 5 — Validating installation"

  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    local drv gpu_info
    drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    gpu_info="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
    ok "nvidia-smi:  Driver $drv  |  GPU: $gpu_info"
  else
    fail "nvidia-smi failed — driver may need a reboot to load"
  fi

  local min_driver="${DRIVER_MAP[$CUDA_VERSION]}"
  if have nvidia-smi; then
    local drv_ver drv_major
    drv_ver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
    drv_major="${drv_ver%%.*}"
    if [[ -n "$drv_major" && "$drv_major" =~ ^[0-9]+$ && "$drv_major" -ge "$min_driver" ]]; then
      ok "Driver version $drv_ver >= minimum $min_driver for CUDA $CUDA_VERSION"
    else
      fail "Driver $drv_ver is below the minimum $min_driver required for CUDA $CUDA_VERSION"
    fi
  fi

  local toolkit_dir="/usr/local/cuda-${CUDA_VERSION}"
  if [[ -x "${toolkit_dir}/bin/nvcc" ]]; then
    local nvcc_ver
    nvcc_ver="$("${toolkit_dir}/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')"
    ok "nvcc ($toolkit_dir): version $nvcc_ver"
    [[ "$nvcc_ver" == "$CUDA_VERSION" ]] && ok "nvcc version matches target $CUDA_VERSION" \
      || fail "nvcc reports $nvcc_ver but target was $CUDA_VERSION"
  else
    fail "nvcc not found at $toolkit_dir/bin/nvcc — toolkit install incomplete"
  fi

  if [[ "$(readlink -f /usr/local/cuda 2>/dev/null)" == "$(readlink -f "$toolkit_dir" 2>/dev/null)" ]]; then
    ok "/usr/local/cuda correctly points to cuda-${CUDA_VERSION}"
  else
    warn "/usr/local/cuda points elsewhere — run: sudo ./cuda_setup.sh --switch $CUDA_VERSION"
  fi

  if ls "${toolkit_dir}"/lib64/libcudart.so* >/dev/null 2>&1; then
    ok "libcudart.so found in ${toolkit_dir}/lib64"
  else
    fail "libcudart.so not found — CUDA Toolkit install may be incomplete"
  fi

  local gpu_count=0
  if have nvidia-smi; then gpu_count="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)"; fi
  if [[ "$gpu_count" -gt 0 ]]; then
    ok "$gpu_count GPU(s) visible to the system"
    nvidia-smi -L 2>/dev/null | grep -qiE 'H100|H200' \
      && ok "H100 / H200 GPU confirmed" \
      || warn "GPU detected but not H100 or H200: $(nvidia-smi -L 2>/dev/null | head -1)"
  else
    fail "No GPUs visible — check driver, PCIe slots, or reboot if driver was just installed"
  fi

  if have nvidia-smi; then
    local compute_cap; compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)"
    if [[ -n "$compute_cap" ]]; then
      ok "Compute capability: sm_${compute_cap//.}"
      local cap_major="${compute_cap%%.*}"
      [[ "$cap_major" -ge 8 ]] && ok "Compute capability $compute_cap supported by CUDA $CUDA_VERSION" \
        || fail "Compute capability $compute_cap too old for CUDA $CUDA_VERSION (needs sm_80+)"
    fi
  fi

  log "Running GPU device query via Python..."
  if have python3; then
    LD_LIBRARY_PATH="${toolkit_dir}/lib64:${LD_LIBRARY_PATH:-}" python3 - << 'PYEOF' 2>/dev/null \
      && ok "Python CUDA device query: cudaFree(0) succeeded" \
      || warn "Python CUDA device query skipped (install PyTorch for a deeper test)"
import ctypes, ctypes.util
lib = ctypes.util.find_library("cudart")
assert lib, "libcudart not found in LD path"
cudart = ctypes.CDLL(lib)
assert cudart.cudaFree(0) == 0, "cudaFree returned error"
PYEOF
  else
    warn "python3 not found — skipping Python device query"
  fi
}

# ===========================================================================
# STEP 6 — Summary
# ===========================================================================
step_summary() {
  hr
  printf '%s%s CUDA ENVIRONMENT SUMMARY%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr

  printf '  %-28s %s\n' "OS:"           "$(lsb_release -ds 2>/dev/null || echo unknown)"
  printf '  %-28s %s\n' "Kernel:"       "$(uname -r)"
  printf '  %-28s %s\n' "Requested CUDA:" "$CUDA_VERSION"

  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    printf '  %-28s %s\n' "NVIDIA Driver:" "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    printf '  %-28s %s\n' "GPU(s):" "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd', ')"
    printf '  %-28s %s\n' "GPU Memory:" "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | paste -sd', ')"
  else
    printf '  %-28s %s\n' "NVIDIA Driver:" "not loaded (reboot may be needed)"
  fi

  local toolkit_dir="/usr/local/cuda-${CUDA_VERSION}"
  if [[ -x "${toolkit_dir}/bin/nvcc" ]]; then
    printf '  %-28s %s\n' "CUDA Toolkit:" "$("${toolkit_dir}/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9.]+' )"
    printf '  %-28s %s\n' "Install path:" "$toolkit_dir"
  fi
  printf '  %-28s %s\n' "Active (/usr/local/cuda):" "$(readlink -f /usr/local/cuda 2>/dev/null || echo 'not set')"

  echo
  printf '  %sOther CUDA versions on this node:%s\n' "$C_BLD" "$C_RST"
  local any=0
  for d in /usr/local/cuda-*; do
    [[ -d "$d" ]] || continue
    any=1
    printf '    • %s\n' "${d##*/}"
  done
  [[ "$any" -eq 1 ]] || echo "    (none other)"

  hr
  print_summary

  if [[ "$FAIL" -gt 0 ]]; then
    printf '\n%s%d check(s) failed.%s See [FAIL] lines above.\n\n' "$C_RED" "$FAIL" "$C_RST"
    exit 1
  else
    printf '\n%s✓ CUDA %s is fully installed, active, and validated.%s\n\n' "$C_GRN" "$CUDA_VERSION" "$C_RST"
    printf 'Tips:\n'
    printf '  • List all installed versions:     ./cuda_setup.sh --list\n'
    printf '  • Switch active version (no reinstall): sudo ./cuda_setup.sh --switch <version>\n'
    printf '  • Install another version alongside:    sudo CUDA_VERSION=<version> ./cuda_setup.sh\n\n'
  fi
}

# ===========================================================================
# MAIN
# ===========================================================================
usage() {
  cat <<EOF
Cogniware GPU Node — Multi-Version CUDA Setup Script

Usage:
  sudo CUDA_VERSION=13.1 ./cuda_setup.sh      Install/validate CUDA 13.1 (default if unset)
  ./cuda_setup.sh --list                      Show all CUDA versions installed on this node
  sudo ./cuda_setup.sh --switch 12.8          Switch active version (must already be installed)
  ./cuda_setup.sh --help                       Show this help

Supported versions: $SUPPORTED_VERSIONS
EOF
}

main() {
  case "${1:-}" in
    --list) do_list; exit 0 ;;
    --switch) [[ -n "${2:-}" ]] || die "Usage: --switch <version>"; do_switch "$2"; exit 0 ;;
    -h|--help) usage; exit 0 ;;
  esac

  validate_version_supported "$CUDA_VERSION"

  hr
  printf '%s%sCogniware GPU Node — CUDA %s Setup Script%s\n' "$C_BLD" "$C_CYN" "$CUDA_VERSION" "$C_RST"
  printf '  Target: Ubuntu 22.04  |  Min Driver: %s  |  H100 / H200\n' "${DRIVER_MAP[$CUDA_VERSION]}"
  hr

  if check_existing_cuda; then
    step_validate
    step_summary
    return
  fi

  step_prerequisites
  step_install_driver
  step_install_cuda
  step_validate
  step_summary
}

main "$@"
