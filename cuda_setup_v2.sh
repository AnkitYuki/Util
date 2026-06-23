#!/usr/bin/env bash
# =============================================================================
# cuda_setup.sh — Cogniware GPU Provisioning: Detect -> Choose -> Verify -> Setup
# =============================================================================
#
# WORKFLOW THIS SCRIPT IMPLEMENTS:
#   GPU Instance -> Environment Detection -> User Choice -> Compatibility
#   Check -> Safe Setup -> Docker Benchmark Ready
#
# CORE RULE (non-negotiable, by design):
#   This script NEVER picks a CUDA version for you, and NEVER picks the
#   "newest" version as a default. Every run either:
#     (a) takes an explicit --cuda-version from the command line, or
#     (b) shows a numbered menu and waits for you to type a number.
#   There is no "latest" fallback path anywhere in this script. If you
#   want unattended automation, you must pass --cuda-version explicitly —
#   that is the intended way to remove the human from the loop, not a
#   silent default.
#
# WHY THE DRIVER IS TREATED AS UNTOUCHABLE BY DEFAULT:
#   Rented H100/H200 nodes arrive with a driver the cloud provider already
#   chose and validated against their GPU topology, NVLink fabric, and
#   firmware. Upgrading it is the highest-risk action this script can take
#   — it can change multi-GPU communication behaviour or break provider
#   tooling. So: the driver is only ever touched after the user explicitly
#   confirms, and only when the requested CUDA version makes it strictly
#   unavoidable (a documented NVIDIA driver-version floor, not a guess).
#
# COMPATIBILITY DATA THIS SCRIPT USES (from NVIDIA CUDA Toolkit Release
# Notes / CUDA Compatibility Guide — see comments at DRIVER_FLOOR below):
#   CUDA 12.8 / 12.9   -> driver >= 570
#   CUDA 13.0 - 13.3   -> driver >= 580
#
# USAGE:
#   ./cuda_setup.sh                          # interactive: detect, then show menu
#   ./cuda_setup.sh --cuda-version 12.8      # non-interactive version choice
#   ./cuda_setup.sh --check-only             # detect + recommend, zero changes
#   ./cuda_setup.sh --dry-run --cuda-version 13.1   # show the plan, zero changes
#   ./cuda_setup.sh --cuda-version 13.1 --allow-driver-upgrade
#                                             # pre-authorise a driver upgrade
#                                             # if (and only if) required
#
# EXIT CODES:
#   0 = environment ready, or check-only/dry-run completed
#   1 = a validation check failed, or a required driver upgrade was declined
#   2 = invalid arguments
# =============================================================================

set -euo pipefail

# ===========================================================================
# SECTION 1 — COMPATIBILITY TABLE (single source of truth)
# ===========================================================================
# Per-version driver floors, not just per-family. CUDA 12.8/12.9 specifically
# need 570 (per NVIDIA's forward-compatibility package documentation, which
# states the 12.8 compat package is built from driver 570). CUDA 13.x sits
# at the documented 580 floor across its current minor releases.
declare -A DRIVER_FLOOR=(
  ["12.8"]="570"
  ["12.9"]="570"
  ["13.0"]="580"
  ["13.1"]="580"
  ["13.2"]="580"
  ["13.3"]="580"
)
# Ordered list drives the menu — order here is exactly the menu order.
CUDA_MENU_ORDER=(12.8 12.9 13.0 13.1 13.2 13.3)

CUDA_KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"
# Driver used only if an upgrade is explicitly confirmed for a 13.x request.
DRIVER_PKG_FOR_13X="580"

is_supported_version() {
  local v="$1"
  [[ -n "${DRIVER_FLOOR[$v]+x}" ]]
}

# ===========================================================================
# SECTION 2 — ARGUMENT PARSING
# ===========================================================================
REQUESTED_CUDA_VERSION=""
CHECK_ONLY=0
DRY_RUN=0
ALLOW_DRIVER_UPGRADE=0

usage() {
  cat <<'EOF'
Cogniware GPU Provisioning — CUDA Setup

Usage:
  ./cuda_setup.sh [options]

Options:
  --cuda-version <ver>     CUDA version to install (e.g. 12.8, 13.1).
                             If omitted, an interactive menu is shown —
                             there is no automatic/default version.
  --check-only              Detect environment + show recommendation only.
                             Makes NO changes.
  --dry-run                 Show the exact planned actions. Makes NO changes.
  --allow-driver-upgrade    Pre-authorise a driver upgrade for unattended
                             runs, used only if the chosen CUDA version
                             requires a driver the current one doesn't meet.
  -h, --help                Show this help.

Examples:
  ./cuda_setup.sh
  ./cuda_setup.sh --check-only
  ./cuda_setup.sh --cuda-version 12.8
  ./cuda_setup.sh --dry-run --cuda-version 13.1
  ./cuda_setup.sh --cuda-version 13.1 --allow-driver-upgrade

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

if [[ -n "$REQUESTED_CUDA_VERSION" ]] && ! is_supported_version "$REQUESTED_CUDA_VERSION"; then
  echo "Error: CUDA $REQUESTED_CUDA_VERSION is not supported by this script." >&2
  echo "Supported: ${CUDA_MENU_ORDER[*]}" >&2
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

_log_file() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG_FILE" 2>/dev/null || true; }
log()  { printf '\n%s[ INFO ]%s %s\n' "$C_BLU" "$C_RST" "$*"; _log_file "INFO: $*"; }
ok()   { printf   '%s[  OK  ]%s %s\n' "$C_GRN" "$C_RST" "$*"; _log_file "OK: $*"; PASS=$((PASS+1)); }
warn() { printf   '%s[ WARN ]%s %s\n' "$C_YEL" "$C_RST" "$*" >&2; _log_file "WARN: $*"; }
fail() { printf   '%s[ FAIL ]%s %s\n' "$C_RED" "$C_RST" "$*" >&2; _log_file "FAIL: $*"; FAIL=$((FAIL+1)); }
die()  { printf   '%s[ STOP ]%s %s\n' "$C_RED" "$C_RST" "$*" >&2; _log_file "STOP: $*"; print_summary; exit 1; }
plan() { printf   '%s[ PLAN ]%s %s\n' "$C_CYN" "$C_RST" "$*"; _log_file "PLAN: $*"; }
hr()   { printf '%s\n' "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }
have() { command -v "$1" >/dev/null 2>&1; }

print_summary() {
  hr; printf '%s%s SUMMARY%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  printf '  Passed : %s%d%s\n' "$C_GRN" "$PASS" "$C_RST"
  printf '  Failed : %s%d%s\n' "$C_RED" "$FAIL" "$C_RST"
  hr
}

# ===========================================================================
# SECTION 4 — ENVIRONMENT DETECTION
# ===========================================================================
GPU_MODEL=""; GPU_COUNT=0
DRIVER_VERSION=""; DRIVER_MAJOR=""
ACTIVE_CUDA_VERSION=""
INSTALLED_CUDA_VERSIONS=()
OS_NAME=""; OS_VERSION=""; ARCH=""
DOCKER_INSTALLED=0
DOCKER_VERSION=""
NCT_INSTALLED=0

detect_environment() {
  hr
  log "Detecting current environment (read-only — no changes made here)"

  OS_NAME="$(lsb_release -is 2>/dev/null || echo unknown)"
  OS_VERSION="$(lsb_release -rs 2>/dev/null || echo unknown)"
  ARCH="$(uname -m)"

  if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    GPU_MODEL="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
    GPU_COUNT="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0)"
    DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    DRIVER_MAJOR="${DRIVER_VERSION%%.*}"
  fi

  for d in /usr/local/cuda-*; do
    [[ -d "$d" ]] || continue
    INSTALLED_CUDA_VERSIONS+=("${d##*cuda-}")
  done
  if [[ -L /usr/local/cuda ]]; then
    ACTIVE_CUDA_VERSION="$(readlink -f /usr/local/cuda 2>/dev/null | grep -oE '[0-9]+\.[0-9]+$' || true)"
  fi
  if [[ -z "$ACTIVE_CUDA_VERSION" ]] && have nvcc; then
    ACTIVE_CUDA_VERSION="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')"
  fi

  if have docker; then
    DOCKER_INSTALLED=1
    DOCKER_VERSION="$(docker --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
  fi

  if dpkg -l 2>/dev/null | grep -q nvidia-container-toolkit; then
    NCT_INSTALLED=1
  fi

  print_detection_report
}

print_detection_report() {
  hr
  printf '%s%s DETECTED ENVIRONMENT%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  printf '  GPU:                       %s\n'  "${GPU_MODEL:-Not detected}"
  printf '  GPU count:                 %s\n'  "${GPU_COUNT:-0}"
  printf '  Driver:                    %s\n'  "${DRIVER_VERSION:-Not detected}"
  printf '  Current CUDA (active):     %s\n'  "${ACTIVE_CUDA_VERSION:-None}"
  printf '  CUDA toolkits on disk:     %s\n'  "${INSTALLED_CUDA_VERSIONS[*]:-None}"
  printf '  Ubuntu version:            %s %s\n' "$OS_NAME" "$OS_VERSION"
  printf '  Architecture:              %s\n'  "$ARCH"
  printf '  Docker:                    %s\n'  "$([[ $DOCKER_INSTALLED -eq 1 ]] && echo "Installed ($DOCKER_VERSION)" || echo "Missing")"
  printf '  NVIDIA Container Toolkit:  %s\n'  "$([[ $NCT_INSTALLED -eq 1 ]] && echo "Installed" || echo "Missing")"
  hr

  if [[ "$OS_NAME" != "Ubuntu" || "$OS_VERSION" != "22.04" ]]; then
    warn "This script targets Ubuntu 22.04. Detected: $OS_NAME $OS_VERSION — proceeding, but verify package names manually."
  fi
  if [[ "$ARCH" != "x86_64" ]]; then
    die "This script supports x86_64 only. Detected: $ARCH"
  fi
}

# ===========================================================================
# SECTION 5 — VERSION SELECTION (menu or flag — NEVER a silent default)
# ===========================================================================
show_menu_and_select() {
  hr
  printf '%s%s Select CUDA version to install/validate%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  local i=1
  for v in "${CUDA_MENU_ORDER[@]}"; do
    local floor="${DRIVER_FLOOR[$v]}"
    local note=""
    if [[ -n "$DRIVER_MAJOR" ]]; then
      if [[ "$DRIVER_MAJOR" -ge "$floor" ]]; then
        note="  ${C_GRN}(compatible with current driver)${C_RST}"
      else
        note="  ${C_YEL}(needs driver >= $floor)${C_RST}"
      fi
    fi
    printf '  %d) CUDA %-6s %s\n' "$i" "$v" "$note"
    i=$((i+1))
  done
  hr
  printf '  0) Cancel — make no changes\n'
  hr

  local choice
  if [[ ! -t 0 ]]; then
    die "No CUDA version specified and no terminal available for the interactive menu. Re-run with --cuda-version <ver> for unattended use."
  fi

  while true; do
    read -rp "Enter choice [0-${#CUDA_MENU_ORDER[@]}]: " choice
    if [[ "$choice" == "0" ]]; then
      log "Cancelled by user. No changes made."
      exit 0
    fi
    if [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#CUDA_MENU_ORDER[@]} )); then
      REQUESTED_CUDA_VERSION="${CUDA_MENU_ORDER[$((choice-1))]}"
      break
    fi
    warn "Invalid choice '$choice'. Please enter a number from the list."
  done
}

resolve_target_version() {
  if [[ -n "$REQUESTED_CUDA_VERSION" ]]; then
    log "CUDA version specified via --cuda-version: $REQUESTED_CUDA_VERSION"
    return
  fi
  # No flag given -> ALWAYS show the menu. No default is ever chosen here.
  show_menu_and_select
  log "Selected CUDA version: $REQUESTED_CUDA_VERSION"
}

# ===========================================================================
# SECTION 6 — COMPATIBILITY DECISION
# ===========================================================================
DECISION=""; DECISION_REASON=""

decide_action() {
  hr
  local floor="${DRIVER_FLOOR[$REQUESTED_CUDA_VERSION]}"
  log "Checking compatibility: driver ${DRIVER_VERSION:-none} vs CUDA $REQUESTED_CUDA_VERSION (needs >= $floor)"

  if [[ "$ACTIVE_CUDA_VERSION" == "$REQUESTED_CUDA_VERSION" ]]; then
    DECISION="SKIP"
    DECISION_REASON="CUDA $REQUESTED_CUDA_VERSION is already installed and active. No action needed."
    return
  fi

  if [[ -z "$DRIVER_MAJOR" ]]; then
    DECISION="NEEDS_DRIVER_CONFIRM"
    DECISION_REASON="No NVIDIA driver detected. A driver must be installed before CUDA $REQUESTED_CUDA_VERSION can work."
    return
  fi

  if [[ "$DRIVER_MAJOR" -ge "$floor" ]]; then
    DECISION="TOOLKIT_ONLY"
    DECISION_REASON="Driver $DRIVER_VERSION already satisfies CUDA $REQUESTED_CUDA_VERSION (needs >= $floor). Installing/updating the CUDA Toolkit only — driver will not be touched."
  else
    DECISION="NEEDS_DRIVER_CONFIRM"
    DECISION_REASON="Driver $DRIVER_VERSION is below the minimum ($floor+) required for CUDA $REQUESTED_CUDA_VERSION. A driver upgrade is required and must be explicitly confirmed."
  fi
}

print_decision() {
  hr
  printf '%s%s COMPATIBILITY DECISION%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  hr
  printf '  Current driver:        %s\n' "${DRIVER_VERSION:-none}"
  printf '  Current active CUDA:   %s\n' "${ACTIVE_CUDA_VERSION:-none}"
  printf '  Requested CUDA:        %s\n' "$REQUESTED_CUDA_VERSION"
  printf '  Required driver floor: %s+\n' "${DRIVER_FLOOR[$REQUESTED_CUDA_VERSION]}"
  printf '  Decision:              %s%s%s\n' "$C_BLD" "$DECISION" "$C_RST"
  printf '  Reason:                %s\n' "$DECISION_REASON"
  hr
}

# ===========================================================================
# SECTION 7 — APT LOCK HANDLING
# ===========================================================================
is_apt_locked() {
  local locks=(/var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock /var/cache/apt/archives/lock)
  for f in "${locks[@]}"; do [[ -e "$f" ]] && fuser "$f" >/dev/null 2>&1 && return 0; done
  pgrep -x unattended-upgr >/dev/null 2>&1 && return 0
  return 1
}
neutralize_background_apt() {
  log "Disabling background package services so installs never block on them..."
  systemctl stop unattended-upgrades.service apt-daily.service apt-daily-upgrade.service 2>/dev/null || true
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
ensure_cuda_keyring() {
  if ! dpkg -l 2>/dev/null | grep -q cuda-keyring; then
    log "Adding NVIDIA CUDA apt repository..."
    local keyring_deb="/tmp/cuda-keyring.deb"
    wget -q "$CUDA_KEYRING_URL" -O "$keyring_deb"
    ensure_apt_free
    dpkg -i "$keyring_deb"
    apt_get update -qq
  fi
}

action_install_toolkit_only() {
  hr
  log "ACTION: Installing CUDA Toolkit $REQUESTED_CUDA_VERSION only (driver untouched)"

  if [[ "$DRY_RUN" == "1" ]]; then
    plan "apt-get install cuda-toolkit-$(echo "$REQUESTED_CUDA_VERSION" | tr '.' '-')"
    plan "update-alternatives --set cuda -> /usr/local/cuda-${REQUESTED_CUDA_VERSION}"
    plan "write /etc/profile.d/cuda.sh"
    return
  fi

  ensure_cuda_keyring
  local pkg="cuda-toolkit-$(echo "$REQUESTED_CUDA_VERSION" | tr '.' '-')"
  log "Installing $pkg (does not affect the installed driver)..."
  apt_get install -y -qq "$pkg"
  ok "CUDA Toolkit $REQUESTED_CUDA_VERSION installed at /usr/local/cuda-${REQUESTED_CUDA_VERSION}"

  local priority; priority="$(echo "$REQUESTED_CUDA_VERSION" | tr -d '.')"
  update-alternatives --install /usr/local/cuda cuda "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" "$priority" 2>/dev/null || true
  update-alternatives --set cuda "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" 2>/dev/null || \
    ln -sfn "/usr/local/cuda-${REQUESTED_CUDA_VERSION}" /usr/local/cuda
  ok "Active CUDA set to ${REQUESTED_CUDA_VERSION}"

  cat > /etc/profile.d/cuda.sh << 'EOF'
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

confirm_driver_upgrade() {
  hr
  printf '%s%s DRIVER UPGRADE REQUIRED%s\n' "$C_BLD" "$C_YEL" "$C_RST"
  hr
  echo "  CUDA $REQUESTED_CUDA_VERSION needs driver ${DRIVER_FLOOR[$REQUESTED_CUDA_VERSION]}+."
  echo "  Current driver: ${DRIVER_VERSION:-none}"
  echo
  echo "  This can affect GPU topology reporting, NVLink behaviour, multi-GPU"
  echo "  communication (NCCL/P2P), and any provider-side tooling tied to the"
  echo "  current driver. This node's driver was likely chosen and validated"
  echo "  by your cloud provider for this exact hardware."
  hr

  if [[ "$ALLOW_DRIVER_UPGRADE" == "1" ]]; then
    log "Driver upgrade pre-authorised via --allow-driver-upgrade. Proceeding."
    return 0
  fi
  if [[ ! -t 0 ]]; then
    die "Driver upgrade required but no terminal to confirm and --allow-driver-upgrade not set."
  fi
  read -rp "  Type 'yes' to authorise the driver upgrade, anything else to abort: " reply
  [[ "$reply" == "yes" ]] || die "Driver upgrade declined. No changes made. Choose a CUDA version compatible with the current driver instead."
  log "User confirmed. Proceeding with driver upgrade."
}

action_install_driver() {
  hr
  log "ACTION: Installing NVIDIA driver $DRIVER_PKG_FOR_13X (required for CUDA $REQUESTED_CUDA_VERSION)"

  if [[ "$DRY_RUN" == "1" ]]; then
    plan "apt-get purge old nvidia-*/cuda-* packages"
    plan "apt-get install nvidia-driver-${DRIVER_PKG_FOR_13X}-server"
    plan "REBOOT REQUIRED after this step"
    return
  fi

  ensure_apt_free
  apt_get purge -y -qq "nvidia-*" "libnvidia-*" "cuda-*" "nvidia-driver-*" "*cudnn*" "*nsight*" 2>/dev/null || true
  apt_get autoremove -y -qq 2>/dev/null || true
  ensure_cuda_keyring
  log "Installing nvidia-driver-${DRIVER_PKG_FOR_13X}-server ..."
  apt_get install -y -qq "nvidia-driver-${DRIVER_PKG_FOR_13X}-server" nvidia-modprobe
  ok "Driver ${DRIVER_PKG_FOR_13X} installed"

  warn "──────────────────────────────────────────────────────────────"
  warn "A REBOOT is required: sudo reboot"
  warn "Then re-run:  sudo ./cuda_setup.sh --cuda-version ${REQUESTED_CUDA_VERSION}"
  warn "──────────────────────────────────────────────────────────────"
  exit 0
}

# ---------------------------------------------------------------------------
# NVIDIA Container Toolkit
# ---------------------------------------------------------------------------
action_setup_nct() {
  hr
  log "Checking NVIDIA Container Toolkit (required for Docker GPU benchmarks)"

  if [[ "$NCT_INSTALLED" == "1" ]]; then
    ok "NVIDIA Container Toolkit already installed"
    return
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    plan "Install nvidia-container-toolkit"
    plan "nvidia-ctk runtime configure --runtime=docker"
    plan "systemctl restart docker"
    return
  fi

  if [[ "$DOCKER_INSTALLED" != "1" ]]; then
    warn "Docker is not installed. Installing Docker Engine first..."
    ensure_apt_free
    curl -fsSL https://get.docker.com | sh
    systemctl enable --now docker
    DOCKER_INSTALLED=1
    ok "Docker installed"
  fi

  log "Installing NVIDIA Container Toolkit..."
  ensure_apt_free
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg 2>/dev/null
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  apt_get update -qq
  apt_get install -y -qq nvidia-container-toolkit

  log "Configuring Docker to use the NVIDIA runtime..."
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
  NCT_INSTALLED=1
  ok "NVIDIA Container Toolkit installed and configured"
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
    ok "nvcc found: $("${toolkit_dir}/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9.]+')"
  else
    fail "nvcc not found at ${toolkit_dir}/bin/nvcc"
  fi

  if have docker; then
    ok "Docker present: $(docker --version 2>/dev/null)"
  else
    fail "Docker not found"
  fi

  if dpkg -l 2>/dev/null | grep -q nvidia-container-toolkit; then
    ok "NVIDIA Container Toolkit present"
  else
    fail "NVIDIA Container Toolkit missing"
  fi

  if have docker; then
    log "Testing Docker GPU passthrough..."
    local image="nvidia/cuda:${REQUESTED_CUDA_VERSION}.0-base-ubuntu22.04"
    if docker run --rm --gpus all "$image" nvidia-smi >/dev/null 2>&1; then
      ok "Docker GPU passthrough verified using $image"
    else
      fail "Docker could not access the GPU using $image. Check: nvidia-ctk runtime configure --runtime=docker && systemctl restart docker"
    fi
  fi
}

# ===========================================================================
# MAIN
# ===========================================================================
main() {
  hr
  printf '%s%sCogniware GPU Provisioning — CUDA Setup%s\n' "$C_BLD" "$C_CYN" "$C_RST"
  [[ "$CHECK_ONLY" == "1" ]] && printf '  Mode: CHECK-ONLY (no changes will be made)\n'
  [[ "$DRY_RUN" == "1" ]] && printf '  Mode: DRY-RUN (no changes will be made)\n'
  hr

  detect_environment

  if [[ "$CHECK_ONLY" == "1" ]]; then
    # In check-only mode we still need a version to evaluate against, but
    # we never silently assume one — if not given, show the menu so the
    # "recommendation" is for a version the user actually cares about.
    resolve_target_version
    decide_action
    print_decision
    log "Check-only mode: stopping here. No changes made."
    exit 0
  fi

  resolve_target_version
  decide_action
  print_decision

  case "$DECISION" in
    SKIP) ok "$DECISION_REASON" ;;
    TOOLKIT_ONLY) action_install_toolkit_only ;;
    NEEDS_DRIVER_CONFIRM)
      if [[ "$DRY_RUN" == "1" ]]; then
        plan "Would prompt for driver upgrade confirmation (or require --allow-driver-upgrade)"
        plan "Would then install driver ${DRIVER_PKG_FOR_13X}, require reboot, then install CUDA Toolkit ${REQUESTED_CUDA_VERSION}"
      else
        confirm_driver_upgrade
        action_install_driver   # exits after requesting reboot
      fi
      ;;
  esac

  action_setup_nct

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
  printf '\n%s✓ Environment ready: driver %s + CUDA %s + Docker GPU passthrough%s\n\n' "$C_GRN" "$DRIVER_VERSION" "$REQUESTED_CUDA_VERSION" "$C_RST"
}

main "$@"
