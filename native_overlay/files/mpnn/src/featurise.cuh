

#pragma once
#include "features.cuh"

namespace mpnn {

constexpr int MAX_REL = 32;
constexpr int POS_ONEHOT = 2 * MAX_REL + 2;
constexpr int POS_DIM = 16;
constexpr int RBF_PAIRS = 25;
constexpr int EDGE_IN = POS_DIM + RBF_PAIRS * NUM_RBF;
constexpr int HIDDEN = 128;

enum Atom { A_N = 0, A_CA = 1, A_C = 2, A_O = 3, A_CB = 4 };

__device__ __constant__ int kPairs[RBF_PAIRS][2] = {
    {A_CA, A_CA}, {A_N, A_N}, {A_C, A_C}, {A_O, A_O}, {A_CB, A_CB},
    {A_CA, A_N}, {A_CA, A_C}, {A_CA, A_O}, {A_CA, A_CB},
    {A_N, A_C}, {A_N, A_O}, {A_N, A_CB},
    {A_CB, A_C}, {A_CB, A_O}, {A_O, A_C},
    {A_N, A_CA}, {A_C, A_CA}, {A_O, A_CA}, {A_CB, A_CA},
    {A_C, A_N}, {A_O, A_N}, {A_CB, A_N},
    {A_C, A_CB}, {A_O, A_CB}, {A_C, A_O},
};

__global__ void edgeFeaturesK(const float* __restrict__ atoms,
                              const int* __restrict__ E_idx,
                              const int* __restrict__ R_idx,
                              const int* __restrict__ chain,
                              const float* __restrict__ Wpos,
                              const float* __restrict__ Bpos,
                              const float* __restrict__ Wedge,
                              const float* __restrict__ gamma,
                              const float* __restrict__ beta,
                              int L, int K, float* __restrict__ out) {
    int e = blockIdx.x;
    if (e >= L * K) return;
    int i = e / K, k = e % K;
    int j = E_idx[e];

    __shared__ float feat[EDGE_IN];

    int offset = R_idx[i] - R_idx[j];
    int same = (chain[i] == chain[j]) ? 1 : 0;
    int d = offset + MAX_REL;
    d = d < 0 ? 0 : (d > 2 * MAX_REL ? 2 * MAX_REL : d);
    d = same ? d : (2 * MAX_REL + 1);
    for (int c = threadIdx.x; c < POS_DIM; c += blockDim.x)
        feat[c] = Wpos[(size_t)c * POS_ONEHOT + d] + Bpos[c];

    for (int p = threadIdx.x; p < RBF_PAIRS; p += blockDim.x) {
        const float* a = atoms + ((size_t)i * 5 + kPairs[p][0]) * 3;
        const float* b = atoms + ((size_t)j * 5 + kPairs[p][1]) * 3;
        float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz + DIST_EPS);
        rbf(dist, feat + POS_DIM + p * NUM_RBF);
    }
    __syncthreads();

    __shared__ float h[HIDDEN];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        float acc = 0.f;
        const float* w = Wedge + (size_t)c * EDGE_IN;
        for (int t = 0; t < EDGE_IN; ++t) acc += w[t] * feat[t];
        h[c] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mean = 0.f;
        for (int c = 0; c < HIDDEN; ++c) mean += h[c];
        mean /= HIDDEN;
        float var = 0.f;
        for (int c = 0; c < HIDDEN; ++c) { float z = h[c] - mean; var += z * z; }
        var /= HIDDEN;
        float inv = rsqrtf(var + 1e-5f);
        for (int c = 0; c < HIDDEN; ++c)
            out[(size_t)e * HIDDEN + c] = (h[c] - mean) * inv * gamma[c] + beta[c];
    }
}

}
