// tests/gemmcheck.cpp - fp32 GEMM numerical correctness check for gfx90c.
//
// Build:
//   hipcc -O2 --offload-arch=gfx90c -Wall -o gemmcheck gemmcheck.cpp \
//         -lhipblas -lrocblas
//
// Run (only on a boot where a MODE2 reset is acceptable):
//   ./gemmcheck
//
// This is the test that catches the SILENTLY WRONG RESULTS produced by
// HSA_OVERRIDE_GFX_VERSION=9.0.0. It computes a 64x64 fp32 GEMM with hipBLAS
// and compares every element against a double-precision CPU reference.
// It prints "VERDICT: CORRECT" or "VERDICT: WRONG RESULTS" and exits 0 only on
// CORRECT.
//
// Why is an exact-zero error expected (and correct)?
//   The inputs are small integers: A[i] = i%7 + 1 (1..7) and B[i] = i%5 + 1
//   (1..5). Each product is at most 35, and each 64-term dot product is at most
//   64 * 35 = 2240. Every input, every product and every partial sum is an
//   integer below 2^24, so all of them are exactly representable in fp32, and
//   the fp32 additions are exact (no rounding). Therefore the GPU result must
//   equal the double-precision reference bit-for-bit: max relative error 0.
//   A nonzero error here would indicate wrong kernels or wrong dispatch, not
//   normal floating-point noise.
//
// WARNING: a HIP job can trigger a MODE2 reset that kills KFD until reboot and
// takes a running Vulkan llama-server with it.

#include <hipblas/hipblas.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kN = 64;
constexpr double kRelTol = 1e-3;

const char *hip_err(hipError_t e) { return hipGetErrorString(e); }
const char *blas_err(hipblasStatus_t s) {
    switch (s) {
        case HIPBLAS_STATUS_SUCCESS: return "SUCCESS";
        case HIPBLAS_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
        case HIPBLAS_STATUS_ALLOC_FAILED: return "ALLOC_FAILED";
        case HIPBLAS_STATUS_INVALID_VALUE: return "INVALID_VALUE";
        case HIPBLAS_STATUS_MAPPING_ERROR: return "MAPPING_ERROR";
        case HIPBLAS_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case HIPBLAS_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
        case HIPBLAS_STATUS_NOT_SUPPORTED: return "NOT_SUPPORTED";
        default: return "UNKNOWN";
    }
}

}  // namespace

int main() {
    std::printf("== gemmcheck (gfx90c fp32 GEMM vs double reference) ==\n");
    std::printf("   size: %dx%d, alpha=1, beta=0, row-major\n", kN, kN);

    // Host data.
    std::vector<float> h_a(kN * kN);
    std::vector<float> h_b(kN * kN);
    std::vector<float> h_c(kN * kN, 0.0f);
    for (int i = 0; i < kN * kN; ++i) {
        h_a[i] = static_cast<float>(i % 7 + 1);
        h_b[i] = static_cast<float>(i % 5 + 1);
    }

    // Device buffers.
    float *d_a = nullptr;
    float *d_b = nullptr;
    float *d_c = nullptr;
    hipError_t e = hipMalloc(&d_a, h_a.size() * sizeof(float));
    if (e == hipSuccess) e = hipMalloc(&d_b, h_b.size() * sizeof(float));
    if (e == hipSuccess) e = hipMalloc(&d_c, h_c.size() * sizeof(float));
    if (e != hipSuccess) {
        std::printf("FAIL: hipMalloc: %s\n", hip_err(e));
        return EXIT_FAILURE;
    }

    e = hipMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float),
                  hipMemcpyHostToDevice);
    if (e == hipSuccess) {
        e = hipMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float),
                      hipMemcpyHostToDevice);
    }
    if (e != hipSuccess) {
        std::printf("FAIL: hipMemcpy: %s\n", hip_err(e));
        (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_c);
        return EXIT_FAILURE;
    }

    hipblasHandle_t handle = nullptr;
    hipblasStatus_t b = hipblasCreate(&handle);
    if (b != HIPBLAS_STATUS_SUCCESS) {
        std::printf("FAIL: hipblasCreate: %s\n", blas_err(b));
        (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_c);
        return EXIT_FAILURE;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // hipBLAS is column-major BLAS. For row-major C = A*B we exploit
    // C^T = B^T * A^T: passing dB first and dA second (both OP_N) yields
    // exactly C in row-major memory. With all dimensions equal to kN the
    // leading dimensions are trivially kN.
    b = hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                     /*m=*/kN, /*n=*/kN, /*k=*/kN,
                     &alpha,
                     d_b, kN,   // B^T (col-major view of row-major B)
                     d_a, kN,   // A^T (col-major view of row-major A)
                     &beta,
                     d_c, kN);
    if (b != HIPBLAS_STATUS_SUCCESS) {
        std::printf("FAIL: hipblasSgemm: %s\n", blas_err(b));
        hipblasDestroy(handle);
        (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_c);
        return EXIT_FAILURE;
    }

    e = hipDeviceSynchronize();
    if (e != hipSuccess) {
        std::printf("FAIL: hipDeviceSynchronize: %s\n", hip_err(e));
        hipblasDestroy(handle);
        (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_c);
        return EXIT_FAILURE;
    }

    e = hipMemcpy(h_c.data(), d_c, h_c.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
    if (e != hipSuccess) {
        std::printf("FAIL: D2H hipMemcpy: %s\n", hip_err(e));
        hipblasDestroy(handle);
        (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_c);
        return EXIT_FAILURE;
    }

    hipblasDestroy(handle);
    (void)hipFree(d_a); (void)hipFree(d_b); (void)hipFree(d_c);

    // Double-precision CPU reference.
    double max_rel = 0.0;
    int mismatches = 0;
    int first_bad = -1;

    for (int r = 0; r < kN; ++r) {
        for (int c = 0; c < kN; ++c) {
            double ref = 0.0;
            for (int k = 0; k < kN; ++k) {
                ref += static_cast<double>(h_a[r * kN + k]) *
                       static_cast<double>(h_b[k * kN + c]);
            }
            const double got = static_cast<double>(h_c[r * kN + c]);
            const double denom = std::fabs(ref) > 1e-12 ? std::fabs(ref) : 1e-12;
            const double rel = std::fabs(got - ref) / denom;
            if (rel > max_rel) max_rel = rel;
            if (!std::isfinite(got) || rel > kRelTol) {
                if (first_bad < 0) first_bad = r * kN + c;
                ++mismatches;
            }
        }
    }

    std::printf("   max rel error : %.6e (tolerance %.1e)\n", max_rel, kRelTol);
    std::printf("   mismatches    : %d/%d\n", mismatches, kN * kN);
    if (first_bad >= 0) {
        const int r = first_bad / kN;
        const int c = first_bad % kN;
        std::printf("   first bad     : C[%d][%d] = %.9g\n", r, c,
                    static_cast<double>(h_c[first_bad]));
    }

    if (mismatches == 0) {
        std::printf("VERDICT: CORRECT\n");
        return EXIT_SUCCESS;
    }
    std::printf("VERDICT: WRONG RESULTS\n");
    return EXIT_FAILURE;
}
