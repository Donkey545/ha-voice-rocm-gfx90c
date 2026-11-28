# ha-voice-rocm-gfx90c

Reproducible notes, configuration and tests for getting **native ROCm/HIP compute
working on an AMD Renoir/Cezanne APU (`gfx90c`)** — the iGPU in a Ryzen 5 PRO
5650GE.

Everything here was learned the hard way on a live Home Assistant voice server.
This repo exists so the next person does not have to repeat the same dead ends
(see [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md)) and does not silently ship wrong
numbers produced by an architecture override.

---

## Hardware

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 5 PRO 5650GE (Cezanne, 6 Zen 3 cores / 12 threads, AVX2+FMA3) |
| iGPU | Radeon Vega 7 (Renoir/Cezanne, **`gfx90c`**), 7 CUs |
| GPU ISA | `gfx90c`, **wave64**, 64 KB LDS, no WMMA/MFMA matrix cores |
| Memory | 64 GB DDR4-3200 dual-channel, shared between CPU and iGPU |
| Reported ISA (during investigation) | `amdgcn-amd-amdhsa--gfx90c:xnack+`, plus `gfx9-generic:xnack+` |
| OS / kernel | Ubuntu, kernel `6.8.0-90-generic` |
| KFD / ROCk | `6.16.13` |
| amdgpu DKMS | `6.16.13` |
| Working userspace | TheRock `10.3.0a20261127` (native `gfx90c` build) |

> The exact `xnack` suffix printed by `rocminfo` depends on the runtime build and
> the boot; always capture the live string before reasoning about ISA
> compatibility. See the field note at the end of `docs/FINDINGS.md`.

---

## The fix in one line

```
amdgpu.noretry=1   +   native gfx90c TheRock userspace   +   NO HSA override
```

- `amdgpu.noretry=1` stops the KFD from arming retry faults for this gfx9 client
  APU while ROCr treats `gfx90c` as xnack-off. Without it, the first
  `hipMemcpy` of a 4 KB buffer hangs, the GPU takes a `MODE2` reset and KFD is
  dead until reboot.
- The stock ROCm 7.2 rocBLAS ships **no `gfx90c` kernels at all**. A native
  `gfx90c` TheRock tarball does.
- Do **not** set `HSA_OVERRIDE_GFX_VERSION`. It is not part of the fix; it is a
  hazard (see the warning below).

A longer write-up, including the failure signature and the evidence, is in
[`docs/FINDINGS.md`](docs/FINDINGS.md).

---

## ⚠️ WARNING: `HSA_OVERRIDE_GFX_VERSION=9.0.0` can produce SILENTLY WRONG RESULTS

`HSA_OVERRIDE_GFX_VERSION=9.0.0` makes the runtime pretend this APU is a
`gfx900` (Polaris/Vega10 discrete card). It was the only way `gfx90c` ever
worked with stock rocBLAS, and it is the single most dangerous thing in this
document.

- With the wrong runtime it can crash immediately (SIGSEGV when no `gfx900`
  kernels are present), which is at least obvious.
- With `gfx900` kernels present it can **run to completion and return numerical
  garbage**. The GEMM does not trap; it produces plausible-looking floats.
- Any benchmark number or inference output produced under the override must be
  treated as untrusted until it is checked against a numerical reference.

The correct state is: **no override, native `gfx90c` kernels**. If you inherit a
script that exports `HSA_OVERRIDE_GFX_VERSION`, remove it. `scripts/verify-gpu.sh`
refuses to run when the variable is set.

---

## Install

### 1. Kernel parameter: `amdgpu.noretry=1`

Follow [`config/grub-cmdline.md`](config/grub-cmdline.md) (recommended), or the
modprobe alternative in [`config/amdgpu-noretry.conf`](config/amdgpu-noretry.conf).
Reboot is required either way, because `amdgpu` loads from the initramfs.

```bash
cat /sys/module/amdgpu/parameters/noretry   # must print: 1
```

The parameter is `0644 root` and is **not** runtime-writable.

### 2. Native `gfx90c` ROCm userspace (TheRock)

```bash
./scripts/install-therock.sh --check-only   # inspect URL + prerequisites
./scripts/install-therock.sh                # download, verify, extract
```

The script installs into `$HOME/rocm-gfx90c` and prints:

```bash
export ROCM_PATH=$HOME/rocm-gfx90c
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$ROCM_PATH/lib64
unset HSA_OVERRIDE_GFX_VERSION
```

The build is `https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx90c-10.3.0a20261127.tar.gz`
(2.03 GiB). The nightly URL changes daily; the script documents how to discover
the newest.

### 3. Device permissions

`/dev/kfd` and `/dev/dri/renderD128` are `root:render 0660`. Any service user
that needs the GPU must be in the `render` group:

```bash
sudo usermod -aG render <service-user>
```

---

## Verify

```bash
./scripts/verify-gpu.sh
```

It compiles `tests/hiptest.cpp` and `tests/gemmcheck.cpp` with
`hipcc --offload-arch=gfx90c`, runs each under a timeout, and prints a PASS/FAIL
summary. It fails loudly unless `VERDICT: CORRECT` is printed by the GEMM test.

Expected (after the fix):

- `rocminfo` enumerates `gfx90c` natively (exit 0).
- `hiptest`: 3/3 PASS — device properties, byte-exact 4 KB copy, kernel launch.
- `gemmcheck`: 64×64 fp32 GEMM matches a double-precision CPU reference with
  `max rel error 0.000000e+00`, `0/4096 mismatches`, `VERDICT: CORRECT`.
- Zero GPU resets during the run.

---

## ⚠️ Operational rule: do not mix HIP and Vulkan in one boot session

Once this APU takes a `MODE2` reset, KFD stays dead **until reboot**, while
Vulkan keeps working. A stray HIP test binary has already killed a live
`llama-server` once (`vk::DeviceLostError`).

- Never run HIP jobs while a Vulkan `llama-server` is serving.
- Run `scripts/verify-gpu.sh` only on a boot where you can afford a reboot.

---

## Performance reality check

For **LLM token generation on this APU, HIP is slower than Vulkan**. Decode is
memory-bandwidth-bound at roughly 50 GB/s aggregate (shared DDR4), and the ROCm
path does not beat the Vulkan backend there.

| Backend | pp512 (t/s) | tg128 (t/s) |
| --- | --- | --- |
| HIP (TheRock gfx90c) | 219 → ~1350 | 53 → 85 |
| Vulkan | — | ~100 |

**Use Vulkan for llama.cpp. Use ROCm for PyTorch** (training/inference of
non-llama.cpp models, where HIP kernels matter more than raw decode bandwidth).

---

## Repository layout

```
README.md                     this file
docs/FINDINGS.md              detailed evidence and root cause
docs/DEAD-ENDS.md             failed approaches, and why not to retry them
config/grub-cmdline.md        recommended kernel-parameter installation
config/amdgpu-noretry.conf    modprobe.d alternative
scripts/install-therock.sh    fetch/verify/extract native gfx90c userspace
scripts/verify-gpu.sh         build + run HIP smoke and GEMM tests
tests/hiptest.cpp             device/copy/kernel smoke test
tests/gemmcheck.cpp           fp32 GEMM vs double CPU reference
```

## Upstream caveats

- `gfx90c` is **Build-Passing but not Sanity-Tested** upstream in ROCm.
- The stable ROCm channel has **no `gfx90c`** package; you need the nightly
  TheRock tarballs.
- The wheel index lags the tarballs by roughly three months.
- The boot still performs one `MODE2` reset during `amdgpu` init, before
  `noretry` can prevent it. This is expected and not a symptom of the bug.

## License

Documentation and test code: MIT. ROCm components retain their own licenses.
