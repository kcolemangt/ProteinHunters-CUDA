

#pragma once
#include <cmath>
#include <cstdint>

namespace mpnn {

constexpr int ATOMS = 4;
constexpr int NUM_RBF = 16;
constexpr float RBF_MIN = 2.f, RBF_MAX = 22.f;
constexpr float DIST_EPS = 1e-6f;

__global__ void virtualCbK(const float* __restrict__ X, float* __restrict__ Cb, int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* n = X + (size_t)i * ATOMS * 3 + 0 * 3;
    const float* ca = X + (size_t)i * ATOMS * 3 + 1 * 3;
    const float* c = X + (size_t)i * ATOMS * 3 + 2 * 3;
    float b[3], d[3], a[3];
    for (int k = 0; k < 3; ++k) { b[k] = ca[k] - n[k]; d[k] = c[k] - ca[k]; }
    a[0] = b[1] * d[2] - b[2] * d[1];
    a[1] = b[2] * d[0] - b[0] * d[2];
    a[2] = b[0] * d[1] - b[1] * d[0];
    for (int k = 0; k < 3; ++k)
        Cb[(size_t)i * 3 + k] = -0.58273431f * a[k] + 0.56802827f * b[k]
                              - 0.54067466f * d[k] + ca[k];
}

__global__ void knnK(const float* __restrict__ Ca, const float* __restrict__ mask,
                     int L, int K, int* __restrict__ E_idx, float* __restrict__ D_out) {
    int i = blockIdx.x;
    if (i >= L) return;
    extern __shared__ float row[];
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        float dx = Ca[(size_t)i * 3 + 0] - Ca[(size_t)j * 3 + 0];
        float dy = Ca[(size_t)i * 3 + 1] - Ca[(size_t)j * 3 + 1];
        float dz = Ca[(size_t)i * 3 + 2] - Ca[(size_t)j * 3 + 2];
        float m = mask[i] * mask[j];
        row[j] = m * sqrtf(dx * dx + dy * dy + dz * dz + DIST_EPS);
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float hi = 0.f;
    for (int j = 0; j < L; ++j) hi = fmaxf(hi, row[j]);
    for (int j = 0; j < L; ++j) {
        float m = mask[i] * mask[j];
        row[j] = row[j] + (1.f - m) * hi;
    }
    for (int s = 0; s < K; ++s) {
        int best = -1; float bestD = 0.f;
        for (int j = 0; j < L; ++j) {
            bool taken = false;
            for (int t = 0; t < s; ++t) if (E_idx[(size_t)i * K + t] == j) { taken = true; break; }
            if (taken) continue;
            if (best < 0 || row[j] < bestD) { best = j; bestD = row[j]; }
        }
        E_idx[(size_t)i * K + s] = best;
        D_out[(size_t)i * K + s] = bestD;
    }
}

__device__ inline void rbf(float d, float* out) {
    const float sigma = (RBF_MAX - RBF_MIN) / NUM_RBF;
    for (int b = 0; b < NUM_RBF; ++b) {
        float mu = RBF_MIN + (RBF_MAX - RBF_MIN) * b / (float)(NUM_RBF - 1);
        float z = (d - mu) / sigma;
        out[b] = expf(-z * z);
    }
}

}
