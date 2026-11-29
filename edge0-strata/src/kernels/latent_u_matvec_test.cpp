// src/kernels/latent_u_matvec_test.cpp - latent_u_matvec (knife-0, STRATA_LATENT_U_GPU) on synthetic rows (#342).
//
// For every routed row r of group g that is not in dst[0..count) (a CPU row), parts[r] must hold U[g] . hq[r]; every
// other row (a GPU row, an unrouted row, a row of another group) must be left as it was.  Checked against a
// double-precision reference for the q8_0 U, and for the row selection alone with Q4 D/U, with no CPU rows, with half
// of them and with all of them, for one token up to a window larger than the kernel's 256-row tile.
#include "strata/kernels/latent.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kE = 512, kG = 8, kK = 10, kELL = 1792, kH = 256, kNb = kELL / 32;
constexpr uint32_t kSentinel = 0x7f7f7f7fu;   // what the test writes into parts before the call

// IEEE half <-> float on the host for normal values (the scales here are normal), so the test needs no cuda_fp16.h.
float half_at(const uint8_t* p) {
    const uint16_t h = (uint16_t) (p[0] | (p[1] << 8));
    const uint32_t bits = ((uint32_t) (h & 0x8000u) << 16) | ((((h >> 10) & 0x1fu) + 112u) << 23) | ((uint32_t) (h & 0x3ffu) << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
void put_half(uint8_t* p, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t mant = bits & 0x7fffffu, round = (mant >> 12) & 1u;   // round to nearest
    uint32_t h = ((bits >> 16) & 0x8000u) | ((((bits >> 23) & 0xffu) - 112u) << 10) | (mant >> 13);
    h += round;
    p[0] = (uint8_t) h;
    p[1] = (uint8_t) (h >> 8);
}

#define CHECK_CUDA(x)                                                                                          \
    do {                                                                                                       \
        const cudaError_t e_ = (x);                                                                            \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } \
    } while (0)

int run_case(std::mt19937& rng, int fmt, int T, int cpu_pct, int& fails) {
    const int n = T * kK, wrow = kNb * (fmt == 4 ? 18 : 34);
    std::vector<uint8_t> u((size_t) kG * kH * wrow), hq((size_t) n * kNb * 36);
    for (auto& b : u) b = (uint8_t) rng();
    for (auto& b : hq) b = (uint8_t) rng();
    std::uniform_real_distribution<float> scale(0.005f, 0.02f);
    for (size_t row = 0; row < (size_t) kG * kH; ++row)   // finite f16 scales in front of each block
        for (int b = 0; b < kNb; ++b) put_half(&u[row * wrow + (size_t) b * (fmt == 4 ? 18 : 34)], scale(rng));
    for (int r = 0; r < n; ++r)
        for (int b = 0; b < kNb; ++b) put_half(&hq[((size_t) r * kNb + b) * 36], scale(rng));
    std::vector<int32_t> labels(kE), ids(n), dst;
    for (int e = 0; e < kE; ++e) labels[e] = e % kG;
    for (int r = 0; r < n; ++r) ids[r] = (r % 7 == 6) ? -1 : (int32_t) (rng() % kE);   // some rows are not routed
    for (int r = 0; r < n; ++r) if (ids[r] >= 0 && (int) (rng() % 100) >= cpu_pct) dst.push_back(r);
    std::shuffle(dst.begin(), dst.end(), rng);
    const int32_t count = (int32_t) dst.size();
    std::vector<bool> cpu_row(n, false);
    for (int r = 0; r < n; ++r) cpu_row[r] = ids[r] >= 0;
    for (int32_t r : dst) cpu_row[r] = false;

    uint8_t *d_u = nullptr, *d_hq = nullptr;
    int32_t *d_labels = nullptr, *d_ids = nullptr, *d_dst = nullptr, *d_count = nullptr;
    float* d_parts = nullptr;
    const size_t parts_bytes = (size_t) n * kH * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_u, u.size()));
    CHECK_CUDA(cudaMalloc(&d_hq, hq.size()));
    CHECK_CUDA(cudaMalloc(&d_labels, kE * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids, n * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_dst, (n + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_count, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_parts, parts_bytes));
    CHECK_CUDA(cudaMemcpy(d_u, u.data(), u.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_labels, labels.data(), kE * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (count > 0) CHECK_CUDA(cudaMemcpy(d_dst, dst.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_count, &count, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_parts, 0x7f, parts_bytes));
    strata::kernels::latent_u_matvec(d_u, d_hq, d_ids, d_labels, d_dst, d_count, kE, n, kELL, kH, kG, d_parts,
                                     nullptr, fmt);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> parts((size_t) n * kH);
    CHECK_CUDA(cudaMemcpy(parts.data(), d_parts, parts_bytes, cudaMemcpyDeviceToHost));

    int touched_wrong = 0, written = 0;
    double err2 = 0.0, ref2 = 0.0;
    for (int r = 0; r < n; ++r) {
        const int g = ids[r] >= 0 ? labels[ids[r]] : -1;
        for (int h = 0; h < kH; ++h) {
            const float got = parts[(size_t) r * kH + h];
            uint32_t bits;
            std::memcpy(&bits, &got, 4);
            if (!cpu_row[r]) { touched_wrong += bits != kSentinel; continue; }
            written += bits != kSentinel;
            if (fmt == 4) continue;   // Q4 D/U: only which rows are written is checked here
            const uint8_t* w = &u[((size_t) g * kH + h) * wrow];
            const uint8_t* x = &hq[(size_t) r * kNb * 36];
            double ref = 0.0;
            for (int b = 0; b < kNb; ++b) {
                long dot = 0;
                for (int k = 0; k < 32; ++k) dot += (long) (int8_t) x[b * 36 + 4 + k] * (long) (int8_t) w[b * 34 + 2 + k];
                ref += (double) half_at(x + b * 36) * (double) half_at(w + b * 34) * (double) dot;
            }
            err2 += (got - ref) * (got - ref);
            ref2 += ref * ref;
        }
    }
    int cpu_rows = 0;
    for (int r = 0; r < n; ++r) cpu_rows += cpu_row[r];
    const double rel = ref2 > 0.0 ? std::sqrt(err2 / ref2) : 0.0;
    const bool ok = touched_wrong == 0 && written == cpu_rows * kH && rel < 1e-5;
    std::printf("%s fmt=%d T=%2d rows=%3d cpu_rows=%3d  rel_l2=%.2e  wrong_rows_touched=%d\n", ok ? "ok  " : "FAIL", fmt,
                T, n, cpu_rows, rel, touched_wrong);
    fails += !ok;
    cudaFree(d_u); cudaFree(d_hq); cudaFree(d_labels); cudaFree(d_ids); cudaFree(d_dst); cudaFree(d_count);
    cudaFree(d_parts);
    return 0;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("latent_u_matvec_test: no GPU, skipped\n");
        return 0;
    }
    std::mt19937 rng(342);
    int fails = 0;
    for (int fmt : {8, 4})
        for (int cpu_pct : {0, 50, 100})
            for (int T : {1, 4, 6, 30})   // 30 tokens = 300 rows: more than one 256-row tile
                if (run_case(rng, fmt, T, cpu_pct, fails) != 0) return 1;
    std::printf("latent_u_matvec_test: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
