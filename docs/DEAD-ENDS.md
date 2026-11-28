# Dead ends

Every approach below was tried and failed. They are documented so nobody burns
another weekend on them. Each entry states **what was tried**, **how it failed**,
and **why**, so you can recognize the same failure when it reappears.

The one working path is recorded in [`FINDINGS.md`](FINDINGS.md): kernel cmdline
`amdgpu.noretry=1` + native `gfx90c` TheRock userspace + **no override**.

---

## 1. Transplanting ROCm 6.3 `gfx900` Tensile kernels into 7.2

**What was tried:** copy the `gfx900` rocBLAS `TensileLibrary*` / `.hsaco` files
from a ROCm 6.3 install into the ROCm 7.2 `rocblas/library/` tree, then run with
`HSA_OVERRIDE_GFX_VERSION=9.0.0`.

**Why it fails:** two independent killers, either one fatal.

### (a) Code-object mismatch: no `xnack` suffix

The ROCm 6.3 deb ships **128 `gfx900` files with no `xnack` suffix** in the
target name, while the APU is reported as **`gfx90c:xnack+`**. A code object
built for `gfx900` (no suffix) does not match a device that wants
`gfx900:xnack+`; the loader rejects it as an incompatible target. This is not a
version-number problem, it is an ISA-string problem, and copying files around
cannot fix it.

### (b) The 6.3 HIP runtime cannot bind the device at all

Even with the files in place, the 6.3 HIP runtime fails during device
enumeration:

```
HSA device gfx900 (PCI ID 1638) has 2 ISAs but can only support a single ISA
-> hipErrorNoDevice
```

The reason: ROCr 7.2 advertises **both** `gfx900:xnack+` and
`gfx9-generic:xnack+` for the agent. A pre-7.0 HIP runtime predates the
**generic ISA** concept and assumes exactly one ISA per agent. It sees two,
declares the device unsupported, and returns `hipErrorNoDevice`. You cannot mix
a 6.3 HIP runtime with a 7.2 ROCr that advertises generic ISAs.

### Plus: silent-wrong-results hazard

Even if both blockers were solved, running `gfx900` code on `gfx90c` is not
validated by anyone. The override has been reported upstream to produce
**numerically wrong results** without erroring. Do not trust it.

**Verdict:** abandoned. Use the native `gfx90c` build instead.

---

## 2. `HSA_OVERRIDE_GFX_VERSION=9.0.0`

**What was tried:** the historical workaround — pretend the APU is a `gfx900`.

**How it failed:**

- With ROCm 7.2 (no `gfx900` kernels present), it **SIGSEGVs immediately**
  because dispatch finds no code object for the pretended target.
- With `gfx900` kernels present (section 1), it can run but per upstream reports
  can produce **silently wrong results** on `gfx90c`.

**Why it is dangerous:** a crash tells you something is wrong. Wrong numbers do
not. A GEMM that returns garbage still exits `0`, still prints a plausible
matrix, and still makes a benchmark look great. Any output produced under the
override is untrusted until it is checked against a numerical reference — which
is precisely what `tests/gemmcheck.cpp` exists to do.

**Verdict:** never use it. Remove it from any inherited environment or service
unit. `scripts/verify-gpu.sh` exits non-zero if it is set.

---

## 3. Userspace-only downgrade to ROCm 6.3

**What was tried:** keep the 6.16.13 kernel/KFD and install ROCm 6.3 userspace
on top, hoping the older rocBLAS would still find `gfx900` kernels.

**Why it was rejected:** a 6.3 userspace against a 6.16.13 KFD is an **untested
ABI pair**. The kernel driver and `libhsa-runtime64` are co-developed; the
ioctl/ABI surface is not guaranteed stable across that gap. Even if enumeration
succeeds, a mismatch here surfaces as exactly the kind of fence timeout and
`MODE2` reset we were trying to escape. It also cannot fix section 1(b): the
KFD still advertises the generic ISA, so pre-7.0 HIP still refuses the device.

**Verdict:** rejected. Do not downgrade only half the stack.

---

## 4. Raising the UMA frame buffer

**What was tried:** increase the iGPU carve-out in firmware/BIOS to give ROCm
more "VRAM".

**Why it does not help:** decode is **bandwidth-bound**, not capacity-bound, and
the existing 16 GB carve-out was already about **5× the model's working set**.
More carve-out cannot raise the ~50 GB/s shared DDR4 ceiling. It also takes
memory away from the CPU, which the voice stack needs.

**Verdict:** no measurable benefit; revert to the original setting.

---

## 5. ONNX int8 dynamic quantization for STT

**What was tried:** dynamic int8 quantization of the speech-to-text model to
speed up decoding on the APU.

**Why it does not help:** only **2–4% faster**. On x86, dynamic quantization
converts weights to int8 but computes with float kernels; the speedup comes only
from lower memory traffic. Zen 3 has **no VNNI**, so there is no integer
dot-product acceleration. Dynamic quantization also only touches `MatMul`
nodes; the rest of the graph (attention, normalization, convolutions) stays
fp32.

**Verdict:** not worth the accuracy risk or the build complexity. Keep fp32/fp16.

---

## Summary table

| Approach | Outcome | Core reason |
| --- | --- | --- |
| `gfx900` Tensile transplant into 7.2 | failed | `xnack` suffix mismatch + pre-7.0 HIP cannot handle dual/generic ISA |
| `HSA_OVERRIDE_GFX_VERSION=9.0.0` | failed / dangerous | SIGSEGV without kernels; silent wrong results with them |
| Userspace-only downgrade to 6.3 | rejected | untested 6.3-user / 6.16.13-KFD ABI pair; generic ISA still breaks HIP |
| Larger UMA frame buffer | no benefit | bandwidth-bound, not capacity-bound; 16 GB already 5× need |
| ONNX int8 dynamic STT | no benefit | 2–4%; no VNNI on Zen 3; only `MatMul` quantized |
