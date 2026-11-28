// tests/hiptest.cpp - minimal HIP smoke test for gfx90c (Renoir/Cezanne).
//
// Build:
//   hipcc -O2 --offload-arch=gfx90c -Wall -o hiptest hiptest.cpp
//
// Run (only on a boot where a MODE2 reset is acceptable):
//   ./hiptest
//
// It checks three things, each independent enough to localize a failure:
//   1. device properties are readable and describe a gfx90c device;
//   2. a 4 KB host->device->host copy is byte-exact (this is the operation
//      that hangs and resets the GPU when amdgpu.noretry is not 1);
//   3. a trivial kernel (a[i] = b[i] + 1) launches and produces correct values.
//
// Exit code: 0 only if all three stages pass.
//
// WARNING: do not run this while a Vulkan llama-server is serving. If the GPU
// takes a MODE2 reset, KFD stays dead until reboot while Vulkan survives.

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIP_CHECK(expr)                                                       \
    do {                                                                      \
        hipError_t err__ = (expr);                                            \
        if (err__ != hipSuccess) {                                            \
            std::fprintf(stderr, "HIP error at %s:%d: %s (%s)\n", __FILE__,   \
                         __LINE__, hipGetErrorString(err__), #expr);          \
            return false;                                                     \
        }                                                                     \
    } while (0)

__global__ void add_one(const int *__restrict__ b, int *__restrict__ a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = b[i] + 1;
    }
}

static bool stage_device_properties() {
    std::printf("--- Stage 1: device properties\n");

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1) {
        std::printf("FAIL: no HIP devices found (count=%d)\n", count);
        return false;
    }
    std::printf("  device count      : %d\n", count);

    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) {
        std::printf("FAIL: hipGetDeviceProperties failed\n");
        return false;
    }

    std::printf("  name              : %s\n", prop.name);
    std::printf("  gcnArchName       : %s\n", prop.gcnArchName);
    std::printf("  multiProcessorCnt : %d\n", prop.multiProcessorCount);
    std::printf("  wavefront size    : %d\n", prop.warpSize);
    std::printf("  totalGlobalMem    : %.1f MiB\n",
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));

    bool ok = true;
    if (std::strlen(prop.name) == 0) {
        std::printf("FAIL: empty device name\n");
        ok = false;
    }
    if (prop.multiProcessorCount < 1) {
        std::printf("FAIL: multiProcessorCount is %d\n", prop.multiProcessorCount);
        ok = false;
    }
    if (std::strstr(prop.gcnArchName, "gfx90c") == nullptr) {
        // Not fatal on a deliberately different machine, but this test targets
        // gfx90c and a different arch means a different investigation.
        std::printf("WARN: gcnArchName does not contain 'gfx90c'\n");
    }

    std::printf("%s: device properties\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool stage_memcpy_4k() {
    std::printf("--- Stage 2: 4 KB byte-exact H2D/D2H copy\n");

    constexpr size_t kBytes = 4096;
    std::vector<unsigned char> host_out(kBytes);
    std::vector<unsigned char> host_in(kBytes);
    for (size_t i = 0; i < kBytes; ++i) {
        host_in[i] = static_cast<unsigned char>((i * 37u + 11u) & 0xffu);
    }

    void *dev = nullptr;
    hipError_t err = hipMalloc(&dev, kBytes);
    if (err != hipSuccess || dev == nullptr) {
        std::printf("FAIL: hipMalloc(4 KB) failed: %s\n", hipGetErrorString(err));
        return false;
    }

    bool ok = true;

    err = hipMemcpy(dev, host_in.data(), kBytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        std::printf("FAIL: H2D hipMemcpy failed: %s\n", hipGetErrorString(err));
        (void)hipFree(dev);
        return false;
    }
    std::printf("  H2D copy          : ok (%zu bytes)\n", kBytes);

    err = hipMemcpy(host_out.data(), dev, kBytes, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        std::printf("FAIL: D2H hipMemcpy failed: %s\n", hipGetErrorString(err));
        (void)hipFree(dev);
        return false;
    }
    std::printf("  D2H copy          : ok (%zu bytes)\n", kBytes);

    size_t mismatches = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < kBytes; ++i) {
        if (host_out[i] != host_in[i]) {
            if (mismatches == 0) {
                first_bad = i;
            }
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        std::printf("FAIL: %zu/%zu bytes differ (first at offset %zu: 0x%02x != 0x%02x)\n",
                    mismatches, kBytes, first_bad, host_out[first_bad],
                    host_in[first_bad]);
        ok = false;
    } else {
        std::printf("  round-trip        : byte-exact (%zu bytes)\n", kBytes);
    }

    (void)hipFree(dev);
    std::printf("%s: 4 KB copy round-trip\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool stage_kernel_launch() {
    std::printf("--- Stage 3: kernel launch a[i] = b[i] + 1 (64 elements)\n");

    constexpr int kElems = 64;
    std::vector<int> host_b(kElems);
    std::vector<int> host_a(kElems, -1);
    for (int i = 0; i < kElems; ++i) {
        host_b[i] = i * 3;
    }

    int *dev_a = nullptr;
    int *dev_b = nullptr;
    if (hipMalloc(&dev_a, kElems * sizeof(int)) != hipSuccess ||
        hipMalloc(&dev_b, kElems * sizeof(int)) != hipSuccess) {
        std::printf("FAIL: hipMalloc for kernel buffers failed\n");
        if (dev_a) (void)hipFree(dev_a);
        if (dev_b) (void)hipFree(dev_b);
        return false;
    }

    if (hipMemcpy(dev_b, host_b.data(), kElems * sizeof(int),
                  hipMemcpyHostToDevice) != hipSuccess) {
        std::printf("FAIL: H2D copy for kernel failed\n");
        (void)hipFree(dev_a);
        (void)hipFree(dev_b);
        return false;
    }

    constexpr int kThreads = 64;
    const int blocks = (kElems + kThreads - 1) / kThreads;
    hipLaunchKernelGGL(add_one, dim3(blocks), dim3(kThreads), 0, 0, dev_b, dev_a,
                       kElems);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::printf("FAIL: kernel launch failed: %s\n", hipGetErrorString(err));
        (void)hipFree(dev_a);
        (void)hipFree(dev_b);
        return false;
    }
    err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        std::printf("FAIL: hipDeviceSynchronize failed: %s\n",
                    hipGetErrorString(err));
        (void)hipFree(dev_a);
        (void)hipFree(dev_b);
        return false;
    }

    if (hipMemcpy(host_a.data(), dev_a, kElems * sizeof(int),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        std::printf("FAIL: D2H copy for kernel failed\n");
        (void)hipFree(dev_a);
        (void)hipFree(dev_b);
        return false;
    }

    size_t mismatches = 0;
    for (int i = 0; i < kElems; ++i) {
        if (host_a[i] != host_b[i] + 1) {
            if (mismatches == 0) {
                std::printf("  first mismatch at i=%d: got %d, want %d\n", i,
                            host_a[i], host_b[i] + 1);
            }
            ++mismatches;
        }
    }

    (void)hipFree(dev_a);
    (void)hipFree(dev_b);

    bool ok = (mismatches == 0);
    if (!ok) {
        std::printf("FAIL: %zu/%d elements wrong\n", mismatches, kElems);
    } else {
        std::printf("  all %d elements correct\n", kElems);
    }
    std::printf("%s: kernel launch\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    std::printf("== hiptest (gfx90c HIP smoke test) ==\n");

    bool ok = true;
    ok = stage_device_properties() && ok;
    ok = stage_memcpy_4k() && ok;
    ok = stage_kernel_launch() && ok;

    std::printf("--------------------------------------\n");
    std::printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
