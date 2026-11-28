#!/usr/bin/env bash
#
# verify-gpu.sh - build and run the gfx90c HIP correctness tests.
#
#   ./verify-gpu.sh             # compile + run both tests
#   ./verify-gpu.sh --build-only # compile only (safe; no GPU job)
#   ./verify-gpu.sh --yes        # do not prompt even if llama-server is running
#
# Two independent checks:
#   1. tests/hiptest.cpp    - device props, 4 KB byte-exact copy, kernel launch
#   2. tests/gemmcheck.cpp  - 64x64 fp32 GEMM vs a double CPU reference
#
# The GEMM step is the important one: it is what catches the SILENT WRONG
# RESULTS produced by HSA_OVERRIDE_GFX_VERSION=9.0.0. This script refuses to
# run at all if that variable is set.
#
# WARNING: a HIP job that triggers a MODE2 reset kills KFD until reboot, and
# takes any running Vulkan process (e.g. llama-server) with it. Run this only
# on a boot where a reboot is acceptable.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-/tmp/ha-voice-rocm-gfx90c-build}"
TIMEOUT="${TIMEOUT:-120}"

BUILD_ONLY=0
ASSUME_YES=0
for arg in "$@"; do
    case "$arg" in
        --build-only) BUILD_ONLY=1 ;;
        --yes|-y)     ASSUME_YES=1 ;;
        -h|--help)
            sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "error: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

fail() { printf '\n[x] %s\n' "$*" >&2; exit 1; }
pass() { printf '[+] %s\n' "$*"; }
warn() { printf '[!] %s\n' "$*" >&2; }

# ---------------------------------------------------------------------------
# Hard guard: never run with the architecture override.
# ---------------------------------------------------------------------------
if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    cat >&2 <<EOF

################################################################################
#  REFUSING TO RUN: HSA_OVERRIDE_GFX_VERSION is set to '$HSA_OVERRIDE_GFX_VERSION'
#
#  This test exists to catch the SILENTLY WRONG RESULTS that the override can
#  produce on gfx90c. Running it under the override would defeat its purpose.
#
#  Unset it first:
#      unset HSA_OVERRIDE_GFX_VERSION
################################################################################

EOF
    exit 3
fi

# ---------------------------------------------------------------------------
# Toolchain
# ---------------------------------------------------------------------------
HIPCC="hipcc"
if [[ -n "${ROCM_PATH:-}" ]]; then
    [[ -x "$ROCM_PATH/bin/hipcc" ]] || fail "ROCM_PATH set but $ROCM_PATH/bin/hipcc is not executable"
    HIPCC="$ROCM_PATH/bin/hipcc"
    export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
command -v "$HIPCC" >/dev/null 2>&1 || fail "hipcc not found (set ROCM_PATH or add it to PATH)"

info_ver=$("$HIPCC" --version 2>&1 | head -1 || true)
echo "==> compiler : $HIPCC"
echo "==> version  : $info_ver"
echo "==> target   : gfx90c"
echo "==> build dir: $BUILD_DIR"
echo

# ---------------------------------------------------------------------------
# Environment sanity
# ---------------------------------------------------------------------------
if [[ -e /dev/kfd ]]; then
    perms=$(stat -c '%A %U:%G' /dev/kfd)
    echo "==> /dev/kfd : $perms"
    if [[ ! -r /dev/kfd || ! -w /dev/kfd ]]; then
        warn "you cannot read/write /dev/kfd. Add yourself to the 'render' group:"
        warn "    sudo usermod -aG render $USER   # then re-login"
    fi
else
    fail "/dev/kfd does not exist - amdgpu/KFD is not loaded"
fi

if ! grep -qx '1' /sys/module/amdgpu/parameters/noretry 2>/dev/null; then
    warn "amdgpu.noretry is not 1 (got '$(cat /sys/module/amdgpu/parameters/noretry 2>/dev/null || echo missing)')."
    warn "Without it the first hipMemcpy may hang and reset the GPU. See config/grub-cmdline.md."
fi

# ---------------------------------------------------------------------------
# Do not silently kill a live Vulkan llama-server.
# ---------------------------------------------------------------------------
if [[ $BUILD_ONLY -eq 0 ]] && pgrep -af 'llama-server' >/dev/null 2>&1; then
    warn "a llama-server process is running:"
    pgrep -af 'llama-server' | sed 's/^/      /' >&2
    warn "A HIP MODE2 reset can kill it (vk::DeviceLostError)."
    if [[ $ASSUME_YES -eq 0 ]]; then
        read -r -p "Continue anyway? [y/N] " ans
        [[ "$ans" =~ ^[Yy]$ ]] || fail "aborted by user"
    fi
fi

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
mkdir -p "$BUILD_DIR"
HIPFLAGS=(-O2 --offload-arch=gfx90c -Wall)

echo "==> building hiptest"
"$HIPCC" "${HIPFLAGS[@]}" -o "$BUILD_DIR/hiptest" "$ROOT_DIR/tests/hiptest.cpp"
pass "hiptest built"

echo "==> building gemmcheck"
"$HIPCC" "${HIPFLAGS[@]}" -o "$BUILD_DIR/gemmcheck" "$ROOT_DIR/tests/gemmcheck.cpp" -lhipblas -lrocblas
pass "gemmcheck built"
echo

if [[ $BUILD_ONLY -eq 1 ]]; then
    pass "build-only complete; nothing executed on the GPU"
    exit 0
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
summary=()
overall=0

run_hiptest() {
    echo "==> running hiptest (timeout ${TIMEOUT}s)"
    local out rc=0
    out=$(timeout "$TIMEOUT" "$BUILD_DIR/hiptest" 2>&1) || rc=$?
    echo "$out"
    if [[ $rc -eq 124 ]]; then
        warn "hiptest TIMED OUT - this is the noretry/fence-hang signature."
        warn "Check dmesg for 'qcm fence wait loop timeout' and reboot."
    elif [[ $rc -ne 0 ]]; then
        warn "hiptest exited $rc"
    fi
    if [[ $rc -eq 0 ]] && echo "$out" | grep -q '^RESULT: PASS$'; then
        summary+=("PASS  hiptest")
    else
        summary+=("FAIL  hiptest")
        overall=1
    fi
}

run_gemmcheck() {
    echo "==> running gemmcheck (timeout ${TIMEOUT}s)"
    local out rc=0
    out=$(timeout "$TIMEOUT" "$BUILD_DIR/gemmcheck" 2>&1) || rc=$?
    echo "$out"
    if [[ $rc -eq 124 ]]; then
        warn "gemmcheck TIMED OUT - possible GPU reset. Reboot before retrying."
    fi
    if echo "$out" | grep -q '^VERDICT: CORRECT$'; then
        summary+=("PASS  gemmcheck (numerically verified)")
    else
        warn "gemmcheck did NOT print 'VERDICT: CORRECT'."
        if echo "$out" | grep -q 'WRONG RESULTS'; then
            warn "NUMERICALLY WRONG RESULTS. Do not trust this GPU stack."
        fi
        summary+=("FAIL  gemmcheck")
        overall=1
    fi
}

run_hiptest
run_gemmcheck

echo
echo "================ SUMMARY ================"
printf '%s\n' "${summary[@]}"
echo "========================================="

if [[ $overall -ne 0 ]]; then
    fail "verification FAILED"
fi
pass "ALL CHECKS PASSED"
