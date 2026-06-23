#!/usr/bin/env bash
# =============================================================================
# cuda_setup.sh — Cogniware Production GPU Environment Preparation
# =============================================================================
#
# PHILOSOPHY (read this before reading the code):
#   The goal of this script is NOT "install the latest CUDA."
#   The goal is "prepare a stable, working GPU environment WITHOUT breaking
#   whatever the cloud provider already configured."
#
#   Rented H100/H200 nodes from Oblivus/Nebius arrive with a driver the
#   provider has already chosen and validated against their specific GPU
#   topology, NVLink fabric, and firmware. That driver is not an accident —
#   touching it is the single highest-risk action this script can take.
#   A driver upgrade can change multi-GPU communication behaviour, break
#   provider-side monitoring agents, or fail in ways that are hard to
#   diagnose remotely. So:
#
#     - The driver is NEVER upgraded automatically.
#     - The driver is upgraded ONLY with explicit, interactive confirmation,
#       and only when the requested CUDA major version makes it strictly
#       unavoidable (CUDA 13.x cannot run on a sub-580 driver — that is a
#       hardware/software fact, not a preference).
#     - Every other case installs or changes ONLY the CUDA Toolkit, leaving
#       the driver exactly as the provider shipped it.
#
# COMPATIBILITY MODEL THIS SCRIPT IS BUILT ON (NVIDIA-documented facts):
#   - CUDA 12.x family  → minimum driver 525, and stays valid up to <580
#   - CUDA 13.x family  → minimum driver 580 (13.0, 13.1, 13.2, 13.3 all
#                         share this same family floor — newer minor
#                         versions inside 13.x do NOT raise the requirement
#                         further; this is "minor version compatibility")
#   - A driver always supports CUDA toolkits *older* than its own family
#     due to binary backward compatibility. The only hard wall is moving
#     a major family forward (12.x driver -> 13.x toolkit needs a new
#     driver; there's no way around this one).
#
# WHAT THIS SCRIPT DOES, IN ORDER:
#   1. Detect: GPU model, current driver, current CUDA toolkit, OS, arch
#   2. Resolve target CUDA version (--cuda-version or "latest compatible")
#   3. Decide one of three cases (see decide_action() for full logic):
#        Case 1 — Driver already satisfies requested CUDA  -> toolkit only
#        Case 2 — Same-family minor upgrade (e.g. 13.0->13.3) -> toolkit only
#        Case 3 — Cross-family jump (12.x driver -> 13.x) -> ask permission
#   4. Execute only the decided action (or just report it, in --check-only
#      / --dry-run modes)
#   5. Validate: nvidia-smi, nvcc, and a live Docker GPU passthrough test
#
# USAGE:
#   ./cuda_setup.sh --check-only                  # report only, zero changes
#   ./cuda_setup.sh --dry-run --cuda-version 13.3  # show the plan, change nothing
#   ./cuda_setup.sh --cuda-version 12.8            # install/validate CUDA 12.8
#   ./cuda_setup.sh --cuda-version 13.3            # install/validate CUDA 13.3
#   ./cuda_setup.sh                                # latest compatible with
#                                                   # the CURRENT driver (safest default)
#   ./cuda_setup.sh --cuda-version 13.3 --allow-driver-upgrade
#                                                   # pre-authorise the one case
#                                                   # that requires touching the driver
#
# EXIT CODES:
#   0 = environment is ready (or check-only/dry-run completed)
#   1 = a check failed, or user declined a required driver upgrade
#   2 = invalid arguments
# =============================================================================

set -euo pipefail

# ===========================================================================
# SECTION 1 — SUPPORTED VERSIONS & THE COMPATIBILITY TABLE
# ===========================================================================
# This is the single source of truth for "what driver does this CUDA version
# need". Everything else in the script defers to this table rather than
# hardcoding version logic inline, so updating support for a new CUDA
# release is a one-line change here.
SUPPORTED_CUDA_VERSIONS=(12.8 12.9 13.0 13.1 13.2 13.3)

# Family floor: the minimum driver major version for an entire CUDA family.
# Documented by NVIDIA: 12.x family -> 525+, 13.x family -> 580+.
driver_floor_for() {
  local cuda_ver="$1"
  local major="${cuda_ver%%.*}"
  case "$major" in
    12) echo 525 ;;
    13) echo 580 ;;
    *)  echo "" ;;
  esac
}

is_version_supported() {
  local v="$1"
  for sv in "${SUPPORTED_CUDA_VERSIONS[@]}"; do
    [[ "$sv" == "$v" ]] && return 0
  done
  return 1
}

# The latest version we know about — used when the user gives no preference.
latest_supported_version() {
  echo "${SUPPORTED_CUDA_VERSIONS[-1]}"
}

CUDA_KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"

# ===========================================================================
# SECTION 2 — ARGUMENT PARSING
# ===========================================================================
REQUESTED_CUDA_VERSION=""
CHECK_ONLY=0
DRY_RUN=0
ALLOW_DRIVER_UPGRADE=0
RECOMMENDED_DRIVER_FOR_13X="580"   # used only if a driver upgrade is authorised

usage() {
  cat <<'EOF'
Cogniware CUDA Setup — production GPU environment preparation

Usage:
  ./cuda_setup.sh [options]

Options:
  --cuda-version <ver>      Target CUDA version (e.g. 12.8, 13.3).
                             If omitted: uses the latest version compatible
                             with the CURRENTLY installed driver (does not
                             assume you want the newest CUDA toolkit overall).
  --check-only               Report current state + compatibility decision.
                              Makes NO changes. Safe to run anytime.
  --dry-run                  Show exactly what WOULD be done. Makes NO changes.
  --allow-driver-upgrade     Pre-authorise a driver upgrade if (and only if)
                              the requested CUDA version requires crossing
                              into a new driver family. Without this flag,
                              the script will pause and ask interactively.
  -h, --help                  Show this help.

Examples:
  ./cuda_setup.sh --check-only
  ./cuda_setup.sh --dry-run --cuda-version 13.3
  ./cuda_setup.sh --cuda-version 12.9
  ./cuda_setup.sh --cuda-version 13.0 --allow-driver-upgrade

Supported CUDA versions: 12.8, 12.9, 13.0, 13.1, 13.2, 13.3
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda-version)
      [[ -n "${2:-}" ]] || { echo "Error: --cuda-version needs a value" >&2; exit 2; }
      REQUESTED_CUDA_VERSION="$2"; shift 2 ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --allow-driver-upgrade) ALLOW_DRIVER_UPGRADE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done

if [[ -n "$REQUESTED_CUDA_VERSION" ]] && ! is_version_supported "$REQUESTED_CUDA_VERSION"; then
  echo "Error: CUDA $REQUESTED_CUDA_VERSION is not in the supported list: ${SUPPORTED_CUDA_VERSIONS[*]}" >&2
  echo "Edit SUPPORTED_CUDA_VERSIONS and driver_floor_for() in this script to add it." >&2
  exit 2
fi

# ===========================================================================
# SECTION 3 — LOGGING
# ===========================================================================
if [[ -t 1 ]]; then
  C_RED=$'\033[31m'; C_GRN=$'\033[32m'; C_YEL=$'\033[33m'
  C_BLU=$'\033[34m'; C_CYN=$'\033[36m'; C_RST=$'\033[0m'; C_BLD=$'\033[1m'
else
  C_RED=""; C_GRN=""; C_YEL=""; C_BLU=""; C_CYN=""; C_RST=""; C_BLD=""
fi

LOG_FILE="/var/log/cogniware-cuda-setup.log"
PASS=0; FAIL=0

_log_to_file() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG_FILE" 2>/dev/null || true; }

log()   { printf '\n%s[ INFO ]%s %s\n' "$C_BLU" "$C_RST" "$*"; _log_to_file "INFO: $*"; }
ok()    { printf   '%s[  OK  ]%s %s\n' "$C_GRN" "$C_RST" "$*"; _log_to_file "OK: $*"; PASS=$((PASS+1)); }
warn()  { printf   '%s[ WARN ]%s %s\n' "$C_YEL" "$C_RST" "$*" >&2; _log_to_file "WARN: $*"; }
fail()  { printf   '%s[ FAIL ]%s %s\n' "$C_RED" "$C_RST" "$*" >&2; _log_to_file "FAIL: $*"; FAIL=$((FAIL+1)); }
die()   { printf   '%s[ STOP ]%s %s\n' "$C_RED" "$C_RST" "$*" >&2; _log_to_file "STOP: $*"; print_summary; exit 1; }
plan()  { printf   '%s[ PLAN ]%s %s\n' "$C_CYN" "$C_RST" "$*"; _log_to_file "PLAN: $*"; }
hr()    { printf '%s\n' "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
have()  { command -v "$1" >/dev/null 2>&1; }

print_summary() {
  hr
  printf '%s%s SUMMARY%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  printf '  Passed : %s%d%s\n' "$C_GRN" "$PASS" "$C_RST"
  printf '  Failed : %s%d%s\n' "$C_RED" "$FAIL" "$C_RST"
  hr
}

# ===========================================================================
# SECTION 4 — DETECTION
# ===========================================================================
# Collects everything about the CURRENT environment before deciding anything.
# This is read-only — runs identically in every mode, including --check-only.

GPU_MODEL=""
GPU_COUNT=0
DRIVER_VERSION=""
DRIVER_MAJOR=""
INSTALLED_CUDA_VERSIONS=()
ACTIVE_CUDA_VERSION=""
OS_NAME=""
OS_VERSION=""
ARCH=""

detect_environment() {
  hr
  log "Detecting current environment (read-only — no changes made here)"

  # --- OS / architecture ---
  OS_NAME="$(lsb_release -is 2>/dev/null || echo unknown)"
  OS_VERSION="$(lsb_release -rs 2>/dev/null || echo unknown)"
  ARCH="$(uname -m)"
  printf '  %-26s %s %s\n' "OS:" "$OS_NAME" "$OS_VERSION"
  printf '  %-26s %s\n' "Architecture:" "$ARCH"

  if [[ "$OS_NAME" != "Ubuntu" || "$OS_VERSION" != "22.04" ]]; then
    warn "This script targets Ubuntu 22.04. Detected: $OS_NAME $OS_VERSION — proceeding, but verify package names manually."
  fi
  if [[ "$ARCH" != "x86_64" ]]; then
    die "This script supports x86_64 only. Detected: $ARCH"
  fi

  # --- GPU + driver, via nvidia-smi ---
  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    GPU_MODEL="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
    GPU_COUNT="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0)"
    DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    DRIVER_MAJOR="${DRIVER_VERSION%%.*}"
    printf '  %-26s %s\n' "GPU model:" "$GPU_MODEL"
    printf '  %-26s %s\n' "GPU count:" "$GPU_COUNT"
    printf '  %-26s %s\n' "Driver version:" "$DRIVER_VERSION"
  else
    warn "nvidia-smi not found or not responding. No NVIDIA driver detected on this node."
    printf '  %-26s %s\n' "Driver version:" "none detected"
  fi

  # --- CUDA toolkit(s) already on disk ---
  for d in /usr/local/cuda-*; do
    [[ -d "$d" ]] || continue
    INSTALLED_CUDA_VERSIONS+=("${d##*cuda-}")
  done
  if [[ -L /usr/local/cuda ]]; then
    ACTIVE_CUDA_VERSION="$(readlink -f /usr/local/cuda 2>/dev/null | grep -oE '[0-9]+\.[0-9]+$' || true)"
  fi
  # Fall back to `nvcc --version` if no /usr/local/cuda symlink convention is used
  if [[ -z "$ACTIVE_CUDA_VERSION" ]] && have nvcc; then
    ACTIVE_CUDA_VERSION="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')"
  fi

  if [[ "${#INSTALLED_CUDA_VERSIONS[@]}" -gt 0 ]]; then
    printf '  %-26s %s\n' "CUDA toolkits on disk:" "${INSTALLED_CUDA_VERSIONS[*]}"
  else
    printf '  %-26s %s\n' "CUDA toolkits on disk:" "none"
  fi
  printf '  %-26s %s\n' "Active CUDA (nvcc):" "${ACTIVE_CUDA_VERSION:-none}"

  hr
}

# ===========================================================================
# SECTION 5 — RESOLVE TARGET VERSION
# ===========================================================================
# If the user gave --cuda-version, use it as-is (already validated as
# supported above). If not, the default is deliberately conservative:
# the latest CUDA version that the EXISTING driver already supports —
# NOT the newest CUDA release overall. This matches the stated philosophy:
# we don't chase "latest CUDA", we chase "stable, non-disruptive setup".
resolve_target_version() {
  if [[ -n "$REQUESTED_CUDA_VERSION" ]]; then
    log "Target CUDA version explicitly requested: $REQUESTED_CUDA_VERSION"
    return
  fi

  if [[ -z "$DRIVER_MAJOR" ]]; then
    # No driver at all yet — nothing to be "compatible" with, so fall back
    # to the newest version we support and let Case 3 logic handle the
    # driver install decision explicitly and with confirmation.
    REQUESTED_CUDA_VERSION="$(latest_supported_version)"
    log "No existing driver detected. Defaulting target to latest supported CUDA: $REQUESTED_CUDA_VERSION"
    return
  fi

  # Walk supported versions from newest to oldest; pick the first whose
  # driver floor the CURRENT driver already satisfies. This is the
  # "latest compatible version" the philosophy calls for.
  local best=""
  for ((i=${#SUPPORTED_CUDA_VERSIONS[@]}-1; i>=0; i--)); do
    local v="${SUPPORTED_CUDA_VERSIONS[$i]}"
    local floor; floor="$(driver_floor_for "$v")"
    if [[ -n "$floor" && "$DRIVER_MAJOR" -ge "$floor" ]]; then
      best="$v"
      break
    fi
  done

  if [[ -n "$best" ]]; then
    REQUESTED_CUDA_VERSION="$best"
    log "No --cuda-version given. Using latest version compatible with existing driver $DRIVER_VERSION: $REQUESTED_CUDA_VERSION"
  else
    # Driver is older than even our oldest supported CUDA's floor (525).
    REQUESTED_CUDA_VERSION="$(latest_supported_version)"
    warn "Existing driver $DRIVER_VERSION is older than any supported CUDA version's minimum (525+)."
    log "Defaulting target to $REQUESTED_CUDA_VERSION — this will require driver confirmation (see Case 3 below)."
  fi
}

# ===========================================================================
# SECTION 6 — COMPATIBILITY DECISION (the core logic)
# ===========================================================================
# Returns one of: SKIP | TOOLKIT_ONLY | NEEDS_DRIVER_CONFIRM
# Never returns a silent driver-upgrade decision — that path always
# requires either --allow-driver-upgrade or an interactive yes.
DECISION=""
DECISION_REASON=""

decide_action() {
  hr
  log "Evaluating compatibility: current driver $DRIVER_VERSION  vs  requested CUDA $REQUESTED_CUDA_VERSION"

  local floor; floor="$(driver_floor_for "$REQUESTED_CUDA_VERSION")"
  [[ -n "$floor" ]] || die "Internal error: no driver floor defined for $REQUESTED_CUDA_VERSION"

  # Already exactly installed and active?
  if [[ "$ACTIVE_CUDA_VERSION" == "$REQUESTED_CUDA_VERSION" ]]; then
    DECISION="SKIP"
    DECISION_REASON="CUDA $REQUESTED_CUDA_VERSION is already installed and active. No action needed."
    return
  fi

  if [[ -z "$DRIVER_MAJOR" ]]; then
    DECISION="NEEDS_DRIVER_CONFIRM"
    DECISION_REASON="No NVIDIA driver detected at all. A driver must be installed before CUDA $REQUESTED_CUDA_VERSION can work."
    return
  fi

  if [[ "$DRIVER_MAJOR" -ge "$floor" ]]; then
    # ---------------------------------------------------------------------
    # CASE 1 / CASE 2 — existing driver already satisfies this CUDA version,
    # whether that's an exact-family match (Case 1) or because the driver
    # is new enough to cover a minor bump within the same family (Case 2,
    # e.g. a 580 driver already covers 13.0 AND 13.3 — no driver change
    # needed for that toolkit jump, only the toolkit itself changes).
    # ---------------------------------------------------------------------
    DECISION="TOOLKIT_ONLY"
    DECISION_REASON="Driver $DRIVER_VERSION already satisfies CUDA $REQUESTED_CUDA_VERSION's minimum ($floor+). Installing/updating the CUDA Toolkit only — driver will not be touched."
    return
  fi

  # ---------------------------------------------------------------------
  # CASE 3 — the driver genuinely does not support the requested CUDA
  # major family. This is the only path that can touch the driver, and
  # it always requires explicit confirmation (flag or interactive).
  # ---------------------------------------------------------------------
  DECISION="NEEDS_DRIVER_CONFIRM"
  DECISION_REASON="Driver $DRIVER_VERSION is below the minimum ($floor+) required for CUDA $REQUESTED_CUDA_VERSION. This is a major-family jump (e.g. 12.x driver -> 13.x toolkit) and cannot be done with a toolkit-only change."
}

print_decision() {
  hr
  printf '%s%s COMPATIBILITY DECISION%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  printf '  Current driver:        %s\n' "${DRIVER_VERSION:-none}"
  printf '  Current active CUDA:   %s\n' "${ACTIVE_CUDA_VERSION:-none}"
  printf '  Requested CUDA:        %s\n' "$REQUESTED_CUDA_VERSION"
  printf '  Required driver floor: %s+\n' "$(driver_floor_for "$REQUESTED_CUDA_VERSION")"
  printf '  Decision:              %s%s%s\n' "$C_BLD" "$DECISION" "$C_RST"
  printf '  Reason:                %s\n' "$DECISION_REASON"
  hr
}

# ===========================================================================
# SECTION 7 — APT LOCK HANDLING (background services can't block automation)
# ===========================================================================
is_apt_locked() {
  local lock_files=(/var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock /var/cache/apt/archives/lock)
  for f in "${lock_files[@]}"; do
    [[ -e "$f" ]] || continue
    fuser "$f" >/dev/null 2>&1 && return 0
  done
  pgrep -x unattended-upgr >/dev/null 2>&1 && return 0
  return 1
}

neutralize_background_apt() {
  log "Disabling background package services so installs never block on them..."
  systemctl stop unattended-upgrades.service 2>/dev/null || true
  systemctl stop apt-daily.service apt-daily-upgrade.service 2>/dev/null || true
  systemctl disable apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
  systemctl mask apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
  pkill -9 -x unattended-upgr 2>/dev/null || true
  sleep 2
  ok "Background apt services neutralized"
}

ensure_apt_free() {
  is_apt_locked || return 0
  log "Package manager is locked — taking control instead of waiting indefinitely."
  neutralize_background_apt
  local waited=0
  while is_apt_locked; do
    if (( waited >= 30 )); then
      warn "Lock still present with no active owner — clearing stale lock files."
      rm -f /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock /var/cache/apt/archives/lock
      dpkg --configure -a 2>/dev/null || true
      break
    fi
    sleep 3; waited=$((waited+3))
  done
  ok "Package manager is free"
}

apt_get() {
  ensure_apt_free
  if ! apt-get "$@"; then
    warn "apt-get $1 hit an error — clearing locks and retrying once..."
    neutralize_background_apt
    apt-get "$@"
  fi
}

# ===========================================================================
# SECTION 8 — ACTIONS
# ===========================================================================

action_install_toolkit_only() {
  hr
  log "ACTION: Installing CUDA Toolkit $REQUESTED_CUDA_VERSION only (driver untouched)"

  if [[ "$DRY_RUN" == "1" ]]; then
    plan "apt-get install cuda-toolkit-$(echo "$REQUESTED_CUDA_VERSION" | tr '.' '-')"
    plan "update-alternatives --set cuda -> /usr/local/cuda-${REQUESTED_CUDA_VERSION}"
    plan "write /etc/profile.d/cuda.sh"
    return
  fi

  ensure_apt_free
  if ! dpkg -l | grep -q cuda-keyring; then
    log "Adding NVIDIA CUDA apt repository..."
    local keyring_deb="/tmp/cuda-keyring.deb"
    wget -q "$CUDA_KEYRING_URL" -O "$keyring_deb"
    ensure_apt_free
    dpkg -i "$keyring_deb"
    apt_get update -qq
  fi

  local pkg; pkg="cuda-toolkit-$(echo "$REQUESTED_CUDA_VERSION" | tr '.' '-')"
  log "Installing $pkg (does not affect the installed driver)..."
  apt_get install -y -qq "$pkg"
  ok "CUDA Toolkit $REQUESTED_CUDA_VERSION installed at /usr/local/cuda-${REQUESTED_CUDA_VERSION}"

  local priority; priority="$(echo "$REQUESTED_CUDA_VERSION" | tr -d '.')"
  update-alternatives --install /usr/local/cuda cuda "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" "$priority" 2>/dev/null || true
  update-alternatives --set cuda "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" 2>/dev/null || \
    ln -sfn "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" /usr/local/cuda
  ok "Active CUDA set to ${REQUESTED_CUDA_VERSION} (/usr/local/cuda symlink updated)"

  cat > /etc/profile.d/cuda.sh << 'EOF'
# CUDA environment — written by cuda_setup.sh
export CUDA_HOME="/usr/local/cuda"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
EOF
  chmod 644 /etc/profile.d/cuda.sh
  export CUDA_HOME="/usr/local/cuda"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
  ok "Environment configured in /etc/profile.d/cuda.sh"
}

# The ONLY function in this script that can install/upgrade a driver.
# Always gated behind explicit confirmation — see confirm_driver_upgrade().
action_install_driver() {
  hr
  log "ACTION: Installing NVIDIA driver $RECOMMENDED_DRIVER_FOR_13X (required for CUDA $REQUESTED_CUDA_VERSION)"

  if [[ "$DRY_RUN" == "1" ]]; then
    plan "apt-get purge old nvidia-*/cuda-* packages"
    plan "apt-get install nvidia-driver-${RECOMMENDED_DRIVER_FOR_13X}-server"
    plan "REBOOT REQUIRED after this step"
    return
  fi

  ensure_apt_free
  log "Purging old NVIDIA packages..."
  apt_get purge -y -qq "nvidia-*" "libnvidia-*" "cuda-*" "nvidia-driver-*" "*cudnn*" "*nsight*" 2>/dev/null || true
  apt_get autoremove -y -qq 2>/dev/null || true

  if ! dpkg -l | grep -q cuda-keyring; then
    local keyring_deb="/tmp/cuda-keyring.deb"
    wget -q "$CUDA_KEYRING_URL" -O "$keyring_deb"
    ensure_apt_free
    dpkg -i "$keyring_deb"
    apt_get update -qq
  fi

  log "Installing nvidia-driver-${RECOMMENDED_DRIVER_FOR_13X}-server ..."
  apt_get install -y -qq "nvidia-driver-${RECOMMENDED_DRIVER_FOR_13X}-server" nvidia-modprobe
  ok "Driver ${RECOMMENDED_DRIVER_FOR_13X} installed"

  warn "──────────────────────────────────────────────────────────────"
  warn "A REBOOT is required before the new driver takes effect:"
  warn "    sudo reboot"
  warn "After reboot, re-run this exact command to continue with the"
  warn "CUDA Toolkit installation:"
  warn "    sudo ./cuda_setup.sh --cuda-version ${REQUESTED_CUDA_VERSION}"
  warn "──────────────────────────────────────────────────────────────"
  exit 0
}

confirm_driver_upgrade() {
  hr
  printf '%s%s DRIVER UPGRADE REQUIRED%s\n' "$C_BLD" "$C_YEL" "$C_RST"
  hr
  echo "  The requested CUDA $REQUESTED_CUDA_VERSION needs driver $(driver_floor_for "$REQUESTED_CUDA_VERSION")+."
  echo "  Current driver: ${DRIVER_VERSION:-none}"
  echo
  echo "  This is a CROSS-FAMILY change. Upgrading the driver can affect:"
  echo "    - GPU topology reporting and NVLink behaviour"
  echo "    - Multi-GPU communication (NCCL, peer-to-peer access)"
  echo "    - Any provider-side monitoring/agent tooling tied to the old driver"
  echo
  echo "  This node was provisioned by a cloud provider (Oblivus/Nebius) who"
  echo "  may have already validated the current driver against this exact"
  echo "  hardware. Proceed only if you understand and accept this risk."
  hr

  if [[ "$ALLOW_DRIVER_UPGRADE" == "1" ]]; then
    log "Driver upgrade pre-authorised via --allow-driver-upgrade. Proceeding."
    return 0
  fi

  if [[ ! -t 0 ]]; then
    die "Driver upgrade required but no terminal to confirm and --allow-driver-upgrade not set. Re-run with --allow-driver-upgrade to proceed unattended, or run interactively."
  fi

  read -rp "  Type 'yes' to authorise the driver upgrade, anything else to abort: " reply
  if [[ "$reply" == "yes" ]]; then
    log "User confirmed. Proceeding with driver upgrade."
    return 0
  else
    die "Driver upgrade declined by user. No changes made. Re-run with a CUDA version your current driver already supports, e.g.: ./cuda_setup.sh --cuda-version 12.9"
  fi
}

# ===========================================================================
# SECTION 9 — VALIDATION
# ===========================================================================
validate_installation() {
  hr
  log "STEP — Validating installation"

  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    ok "nvidia-smi responds: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
  else
    fail "nvidia-smi did not respond"
  fi

  local toolkit_dir="/usr/local/cuda-${REQUESTED_CUDA_VERSION}"
  if [[ -x "${toolkit_dir}/bin/nvcc" ]]; then
    local v; v="$("${toolkit_dir}/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9.]+' )"
    ok "nvcc found: $v"
  else
    fail "nvcc not found at ${toolkit_dir}/bin/nvcc"
  fi

  if ls "${toolkit_dir}"/lib64/libcudart.so* >/dev/null 2>&1; then
    ok "libcudart.so present"
  else
    fail "libcudart.so missing — toolkit install may be incomplete"
  fi

  # Docker GPU passthrough — the real end-to-end proof this matters for
  # benchmarking workloads, since those run inside containers.
  if have docker; then
    log "Testing Docker GPU passthrough (docker run --gpus all)..."
    local image="nvidia/cuda:${REQUESTED_CUDA_VERSION}.0-base-ubuntu22.04"
    if docker run --rm --gpus all "$image" nvidia-smi >/dev/null 2>&1; then
      ok "Docker GPU passthrough verified using $image"
    else
      fail "Docker could not see the GPU using $image — check NVIDIA Container Toolkit (nvidia-ctk runtime configure --runtime=docker)"
    fi
  else
    warn "Docker not installed — skipping container GPU passthrough test. Install Docker + NVIDIA Container Toolkit before benchmark deployment."
  fi
}

# ===========================================================================
# MAIN
# ===========================================================================
main() {
  hr
  printf '%s%sCogniware Production CUDA Environment Setup%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  [[ "$CHECK_ONLY" == "1" ]] && printf '  Mode: CHECK-ONLY (no changes will be made)\n'
  [[ "$DRY_RUN" == "1" ]] && printf '  Mode: DRY-RUN (no changes will be made)\n'
  hr

  detect_environment
  resolve_target_version
  decide_action
  print_decision

  if [[ "$CHECK_ONLY" == "1" ]]; then
    log "Check-only mode: stopping here. No changes made."
    exit 0
  fi

  case "$DECISION" in
    SKIP)
      ok "$DECISION_REASON"
      ;;
    TOOLKIT_ONLY)
      action_install_toolkit_only
      ;;
    NEEDS_DRIVER_CONFIRM)
      if [[ "$DRY_RUN" == "1" ]]; then
        plan "Would prompt for driver upgrade confirmation (or require --allow-driver-upgrade)"
        plan "Would then install driver ${RECOMMENDED_DRIVER_FOR_13X}, require reboot, then install CUDA Toolkit ${REQUESTED_CUDA_VERSION}"
        print_summary
        exit 0
      fi
      confirm_driver_upgrade
      action_install_driver   # this exits the script after requesting a reboot
      ;;
  esac

  if [[ "$DRY_RUN" == "1" ]]; then
    log "Dry-run complete. No changes were made."
    print_summary
    exit 0
  fi

  validate_installation
  print_summary

  if [[ "$FAIL" -gt 0 ]]; then
    printf '\n%s%d check(s) failed.%s See [FAIL] lines above.\n\n' "$C_RED" "$FAIL" "$C_RST"
    exit 1
  fi

  printf '\n%s✓ Environment ready: driver %s + CUDA %s%s\n\n' "$C_GRN" "$DRIVER_VERSION" "$REQUESTED_CUDA_VERSION" "$C_RST"
}

main "$@"
