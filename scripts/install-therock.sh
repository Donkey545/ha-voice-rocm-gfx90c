#!/usr/bin/env bash
#
# install-therock.sh - install a native gfx90c ROCm userspace (TheRock nightly)
#                      for the Renoir/Cezanne iGPU in a Ryzen 5 PRO 5650GE.
#
# Why: stock ROCm rocBLAS ships no gfx90c kernels (and removed the gfx900 ones
# in 6.4). TheRock publishes per-arch tarballs; the gfx90c one contains real
# gfx90c Tensile libraries, so no HSA_OVERRIDE_GFX_VERSION is needed.
#
# Usage:
#   ./install-therock.sh              # download + verify + extract
#   ./install-therock.sh --check-only # check prerequisites, print URL, exit
#   ./install-therock.sh --force      # re-extract over an existing install
#
# Env overrides:
#   THEROCK_URL   use a specific tarball URL (pin a version you validated)
#   ROCM_DIR      install directory (default: $HOME/rocm-gfx90c)
#   DL_DIR        download directory (default: $HOME/rocm-dl)
#
# NOTE: the nightly URL contains a date and changes every day. The default
# below is the build that was validated on this hardware. To discover the
# newest gfx90c tarball:
#
#   curl -sS https://nightly.repo.amd.com/rocm/core/tarball/ \
#     | grep -oE 'therock-dist-linux-gfx90c-[0-9a-z.]+\.tar\.gz' \
#     | sort -u | tail -1
#
set -euo pipefail

ARCH="gfx90c"
DEFAULT_URL="https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx90c-10.3.0a20261127.tar.gz"
URL="${THEROCK_URL:-$DEFAULT_URL}"
DL_DIR="${DL_DIR:-$HOME/rocm-dl}"
ROCM_DIR="${ROCM_DIR:-$HOME/rocm-gfx90c}"

CHECK_ONLY=0
FORCE=0

for arg in "$@"; do
    case "$arg" in
        --check-only) CHECK_ONLY=1 ;;
        --force)      FORCE=1 ;;
        -h|--help)
            sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "error: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

info() { printf '[*] %s\n' "$*"; }
ok()   { printf '[+] %s\n' "$*"; }
warn() { printf '[!] %s\n' "$*" >&2; }
die()  { printf '[x] %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Prerequisites
# ---------------------------------------------------------------------------
info "checking prerequisites"

for cmd in curl tar gzip; do
    command -v "$cmd" >/dev/null 2>&1 || die "missing required command: $cmd"
done

if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    warn "HSA_OVERRIDE_GFX_VERSION is set to '$HSA_OVERRIDE_GFX_VERSION'."
    warn "This native build does not need it, and the override can produce"
    warn "SILENTLY WRONG RESULTS on gfx90c. Unset it before running anything:"
    warn "    unset HSA_OVERRIDE_GFX_VERSION"
fi

# gfx90c must actually be present on this machine.
if command -v rocminfo >/dev/null 2>&1; then
    rocminfo_out="$(rocminfo 2>/dev/null || true)"
    if ! grep -q "$ARCH" <<<"$rocminfo_out"; then
        warn "rocminfo does not report $ARCH. This install is built for $ARCH only."
        warn "Continuing, but the runtime will not find a matching device."
    fi
else
    warn "rocminfo not found; cannot pre-check for $ARCH."
fi

# ~2.1 GiB download + ~8.7 GiB extracted. Require ~12 GiB free in DL_DIR's fs.
need_kb=$((12 * 1024 * 1024))
mkdir -p "$DL_DIR"
avail_kb=$(df -Pk "$DL_DIR" | awk 'NR==2 {print $4}')
if [[ -n "$avail_kb" && "$avail_kb" -lt "$need_kb" ]]; then
    die "not enough free space in $DL_DIR (need ~12 GiB, have $((avail_kb / 1024 / 1024)) GiB)"
fi

TARBALL="$DL_DIR/$(basename "$URL")"

# ---------------------------------------------------------------------------
# Report / check-only
# ---------------------------------------------------------------------------
echo
info "architecture : $ARCH"
info "tarball URL  : $URL"
info "download to  : $TARBALL"
info "install to   : $ROCM_DIR"
info "env override : HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-<unset>}"
echo

if [[ $CHECK_ONLY -eq 1 ]]; then
    info "checking that the URL is reachable"
    if curl -fsSLI --max-time 30 "$URL" >/dev/null; then
        ok "URL is reachable"
    else
        die "URL is not reachable: $URL"
    fi
    ok "check-only mode: prerequisites OK, nothing downloaded"
    echo
    echo "Environment to use after install:"
    echo "    export ROCM_PATH=\$HOME/rocm-gfx90c"
    echo "    export LD_LIBRARY_PATH=\$ROCM_PATH/lib:\$ROCM_PATH/lib64"
    echo "    unset HSA_OVERRIDE_GFX_VERSION"
    exit 0
fi

# ---------------------------------------------------------------------------
# Download (resumable, verified by curl's exit status)
# ---------------------------------------------------------------------------
if [[ -s "$TARBALL" ]]; then
    info "existing tarball found, resuming/verifying: $TARBALL"
fi

info "downloading (resumable with curl -L -C -):"
curl -L -C - --fail --retry 3 --retry-delay 5 -o "$TARBALL" "$URL"
[[ -s "$TARBALL" ]] || die "download produced an empty file: $TARBALL"

# gzip -t is a full integrity check of the compressed stream.
info "verifying gzip stream integrity"
gzip -t "$TARBALL" || die "tarball is corrupt: $TARBALL"
ok "tarball OK ($(du -h "$TARBALL" | cut -f1))"

# Optional: verify against a SHA256 you supply (recommended for pinned builds).
if [[ -n "${THEROCK_SHA256:-}" ]]; then
    info "verifying SHA256"
    echo "${THEROCK_SHA256}  ${TARBALL}" | sha256sum -c - \
        || die "SHA256 mismatch"
    ok "SHA256 matches"
fi

# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------
if [[ -e "$ROCM_DIR" && -n "$(ls -A "$ROCM_DIR" 2>/dev/null || true)" && $FORCE -eq 0 ]]; then
    warn "$ROCM_DIR already exists and is not empty; skipping extraction."
    warn "Re-run with --force to replace its contents."
else
    info "extracting to $ROCM_DIR (--strip-components=1)"
    mkdir -p "$ROCM_DIR"
    tar -xzf "$TARBALL" -C "$ROCM_DIR" --strip-components=1
    ok "extracted"
fi

# ---------------------------------------------------------------------------
# Sanity check: this must be a real gfx90c build, not a gfx900 repack.
# ---------------------------------------------------------------------------
LIBDIR="$ROCM_DIR/lib/rocblas/library/gfx90c"
if [[ -d "$LIBDIR" ]]; then
    n_hsaco=$(find "$LIBDIR" -maxdepth 1 -name '*.hsaco' | wc -l)
    if [[ "$n_hsaco" -eq 0 ]]; then
        die "no .hsaco files in $LIBDIR - this is not a usable gfx90c build"
    fi
    if [[ -n "$(find "$LIBDIR" -maxdepth 1 -name '*gfx900*' -print -quit)" ]]; then
        die "found gfx900 payload inside a gfx90c build - refusing"
    fi
    ok "rocBLAS gfx90c kernels present: $n_hsaco .hsaco files"
else
    warn "expected $LIBDIR not found; inspect the tarball layout"
fi

if [[ -f "$ROCM_DIR/.info/version" ]]; then
    info "TheRock version: $(cat "$ROCM_DIR/.info/version")"
fi

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
cat <<'EOF'

Install complete. Add these to your shell / service unit:

    export ROCM_PATH=$HOME/rocm-gfx90c
    export LD_LIBRARY_PATH=$ROCM_PATH/lib:$ROCM_PATH/lib64
    unset HSA_OVERRIDE_GFX_VERSION

Then verify with:

    ./scripts/verify-gpu.sh

Reminder: do not run HIP jobs while a Vulkan llama-server is serving. A MODE2
reset kills KFD until reboot (Vulkan survives, so it looks less bad than it is).
EOF
