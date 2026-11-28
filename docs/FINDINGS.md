# Findings

This document records what was actually observed while getting native HIP compute
working on the Renoir/Cezanne `gfx90c` iGPU of a Ryzen 5 PRO 5650GE. It is
deliberately detailed: the failure looked like version skew, and it was not.

Environment under test:

| Component | Version |
| --- | --- |
| Kernel | `6.8.0-90-generic` |
| amdgpu DKMS | `6.16.13` |
| KFD / ROCk module | `6.16.13` |
| ROCm userspace (broken state) | `7.2.0` |
| ROCm userspace (working state) | TheRock `10.3.0a20261127`, native `gfx90c` |
| iGPU | `gfx90c`, 7 CUs, wave64, `gfx90c:xnack+` reported |

---

## 1. The original breakage was NOT version skew

The first hypothesis was a mismatched stack, because the symptoms appeared right
after a ROCm upgrade. That hypothesis was wrong. In the broken state:

- `rocminfo` exited `0` and enumerated the GPU. Userspace and kernel could talk.
- The KFD module reported `ROCk 6.16.13`, matching the `amdgpu` `6.16.13` DKMS
  build for kernel `6.8.0-90-generic`.
- The amdgpu DKMS module was built successfully against the running kernel.
- `dmesg` was clean until the first HIP workload; the failure was triggered by
  the workload, not by load time.

So the userspace stack was internally consistent. The breakage came from
**what the userspace was asked to do** (run kernels that did not exist for this
ASIC) plus **how the kernel handled GPU faults**, not from a version mismatch.

A useful discriminator: Vulkan continued to work perfectly through every ROCm
failure. The hardware, the driver and the memory subsystem were fine. Only the
ROCm/HIP path was affected.

---

## 2. rocBLAS never shipped `gfx90c` kernels

The stock ROCm 7.2 installation contains these rocBLAS library architectures:

```
gfx1030 gfx1100 gfx1101 gfx1102 gfx1150 gfx1151 gfx1200 gfx1201
gfx908 gfx90a gfx942 gfx950
```

There is **no `gfx90c`** and **no `gfx900`**. Counts on the broken install:

```
$ ls /opt/rocm-7.2.0/lib/rocblas/library/ | grep -c gfx90c
0
$ ls /opt/rocm-7.2.0/lib/rocblas/library/ | grep -c gfx900
0
```

`gfx90c` (Renoir/Cezanne) only ever worked with rocBLAS by **impersonating
`gfx900`** through `HSA_OVERRIDE_GFX_VERSION=9.0.0`. That worked because the
gfx9 ISA is close enough that gfx900 code objects execute on gfx90c — which is
exactly why the hazard is silent: the code runs, but nobody validated the
numbers for this ASIC.

The `gfx900` Tensile libraries were deleted upstream in ROCm 6.4:

| ROCm packaging | rocBLAS | `gfx900` Tensile kernels |
| --- | --- | --- |
| 4.3.0 | 6.3 | ✓ present |
| 4.4.0 | 6.4 | ✗ removed |
| 5.2.0 | 7.2 | ✗ removed |

The ROCm 7.2 upgrade on **Nov 4** therefore removed the last usable GEMM path
for this GPU. Before the upgrade the override still found `gfx900` kernels;
after it, there was nothing to dispatch to.

This is the central finding: **the upgrade did not break the runtime, it
deleted the only kernels the override could reach.**

---

## 3. The working solution: a native `gfx90c` TheRock build

AMD's TheRock nightly channel publishes per-architecture source tarballs built
for individual GPU targets. The `gfx90c` one is real, not a `gfx900` repack.

Downloaded artifact:

```
https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx90c-10.3.0a20261127.tar.gz
```

- Size: **2.03 GiB** (2,179,149,758 bytes locally).
- The tarball index is **flat**: files live directly under
  `.../rocm/core/tarball/`, not under a directory-per-architecture layout. This
  matters: scraping `.../tarball/gfx90c/` returns nothing.
- Extracted with `--strip-components=1` into `$HOME/rocm-gfx90c` (~8.7 GiB
  installed).

Evidence that it is genuinely `gfx90c`:

```
$ ls ~/rocm-gfx90c/lib/rocblas/library/gfx90c | wc -l
110
$ ls ~/rocm-gfx90c/lib/rocblas/library/gfx90c | grep -c hsaco
55
$ ls ~/rocm-gfx90c/lib/rocblas/library/gfx90c | grep -c dat
55
```

The 110 files are 55 `Kernels.so-000-gfx90c.hsaco`-style code objects plus 55
matching `TensileLibrary_*_gfx90c.dat` metadata files. Every code object is
suffixed `gfx90c`; there is no `gfx900` payload pretending to be one. The
`.info/version` file reports `10.3.0`.

After extracting, the runtime is selected purely with environment variables:

```bash
export ROCM_PATH=$HOME/rocm-gfx90c
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$ROCM_PATH/lib64
unset HSA_OVERRIDE_GFX_VERSION
```

No override is used or needed with this build.

---

## 4. The blocking symptom before the fix

Without `amdgpu.noretry=1`, the first real HIP memory operation fails
catastrophically:

```
hipMemcpy of 4 KB
  -> hangs
  -> "qcm fence wait loop timeout" in dmesg
  -> GPU MODE2 reset
  -> KFD dead until reboot
```

Key properties of this failure:

- It reproduces with a **4 KB** `hipMemcpy`, i.e. before any interesting
  compute. This is not a kernel bug or a bad GEMM shape; it is the fault path.
- Vulkan keeps working after the ROCm failure. The reset takes out KFD, not the
  display/rendering engine.
- It cannot be recovered in-process. `MODE2` is a full GPU reset; the KFD
  queues never come back.

Root cause: `amdgpu.noretry=-1` (the default) resolves to **retry faults ON**
for gfx9 client APUs, while ROCr treats `gfx90c` as **xnack-off**. The two
sides disagree about whether the GPU may take retryable page faults. The first
copy that touches a not-yet-resident page faults in a way the runtime does not
expect, the fence never completes, and the watchdog resets the GPU.

`amdgpu.noretry=1` makes the kernel and the runtime agree (no retry faults), and
the same `hipMemcpy` completes normally.

---

## 5. Results after `amdgpu.noretry=1`

With `noretry=1` and the native TheRock userspace:

- `rocminfo` enumerates `gfx90c` natively (`Name: gfx90c`, 7 compute units,
  wavefront size 64) and exits `0`.
- `hiptest` (`tests/hiptest.cpp`): **3/3 PASS**
  1. device properties (`hipGetDeviceProperties`: name, `gcnArchName`,
     `multiProcessorCount`);
  2. 4 KB `hipMalloc` + H2D + D2H with byte-exact verification;
  3. trivial `a[i]=b[i]+1` kernel over 64 elements, verified.
- `gemmcheck` (`tests/gemmcheck.cpp`): 64×64 fp32 `hipblasSgemm` compared to a
  double-precision CPU reference:
  - `max rel error 0.000000e+00`
  - `0/4096 mismatches`
  - `VERDICT: CORRECT`
- **Zero GPU resets** during the test run.

An exact-zero error is expected here, not suspicious: the inputs are small
integers (`i%7+1`, `i%5+1`), the 64-term dot products stay far below 2^24, and
fp32 represents every intermediate exactly, so the GPU result must equal the
double reference exactly. See the comment in `tests/gemmcheck.cpp`.

---

## 6. Performance reality check

Short version: **HIP is slower than Vulkan for LLM token generation on this
APU. Use Vulkan for llama.cpp; use ROCm for PyTorch.**

Styx85-era measurements on this box:

| Backend | pp512 (t/s) | tg128 (t/s) |
| --- | --- | --- |
| HIP (native gfx90c) | 219 → ~1350 | 53 → 85 |
| Vulkan | — | ~100 |

Prompt processing improved enormously, but decode is **memory-bandwidth
bound at roughly 50 GB/s** (dual-channel DDR4-3200 shared with the CPU). Neither
backend can escape that ceiling, and Vulkan currently wins decode. The iGPU has
7 CUs and no matrix cores, so the compute side was never the bottleneck for
token generation.

ROCm remains the right choice for PyTorch workloads, where kernel coverage and
library support matter and where the model does not decode one token at a time
through a shared-memory bus.

---

## 7. Operational rule: one backend per boot session

Once this APU takes a `MODE2` reset:

- **KFD stays dead until reboot.**
- **Vulkan keeps working.** This is the trap: the machine looks healthy, the
  desktop and `llama-server` still render, but every HIP call now fails.

A stray HIP test binary killed a live Vulkan `llama-server` once, surfacing as
`vk::DeviceLostError` in the server log. The reset is global to the GPU, so the
Vulkan context died with it.

Rules:

1. Never run HIP jobs while a Vulkan `llama-server` is serving.
2. If any HIP job fails with a fence timeout, assume the GPU is poisoned for
   HIP and reboot before the next attempt.
3. Run `scripts/verify-gpu.sh` only on a boot where a reboot is acceptable.

---

## 8. Device permissions

```
crw-rw---- 1 root render 226, 128 /dev/dri/renderD128
crw-rw---- 1 root render 236,   0 /dev/kfd
```

Both are `root:render 0660`. The login user was already in `render`; any
service account (systemd unit, container user) must be added explicitly:

```bash
sudo usermod -aG render <service-user>
```

Otherwise `hipGetDeviceCount` returns 0 or `hipErrorNoDevice`, which looks like
a driver bug but is a permissions problem.

---

## 9. Upstream caveats

- `gfx90c` is **Build-Passing but not Sanity-Tested** in upstream ROCm CI. It is
  compiled, not validated. Your numerical tests are the only guarantee.
- The **stable** ROCm channel ships **no `gfx90c`** package. Only the nightly
  TheRock tarballs have it.
- The **wheel index lags the tarballs by about three months**. If you install
  PyTorch wheels, they may not match the tarball runtime; check which gfx
  architectures the wheel's bundled libraries actually contain.
- The boot still performs **one `MODE2` reset during `amdgpu` init**, before
  `noretry` can prevent it. This is normal for this APU and is not the bug
  described in section 4.
- The nightly URL includes a date and changes daily. Pin the exact URL you
  validated, or discover the newest with the command in
  `scripts/install-therock.sh`.

---

## Field note: the `xnack` suffix is boot/runtime dependent

The investigation recorded `gfx90c:xnack+` (and `gfx9-generic:xnack+`) from
`rocminfo`. A later re-check on the same machine with ROCm 7.2 and kernel
`6.8.0-90-generic` printed:

```
amdgcn-amd-amdhsa--gfx90c:xnack-
amdgcn-amd-amdhsa--gfx9-generic:xnack-
```

Both ISA strings are listed because ROCr advertises a generic `gfx9-generic`
target alongside the specific one; that dual-ISA advertisement is itself
relevant to the pre-7.0 HIP dead end in `docs/DEAD-ENDS.md`.

Do not assume the suffix. Run `rocminfo | grep amdhsa--` on the exact boot you
are debugging before comparing code-object compatibility. A mismatch in the
`xnack` suffix is enough to make an otherwise-correct kernel unbindable.
