

#pragma once
#include "encoder.cuh"

namespace mpnn {

constexpr int NA_ATOMS = 16;
constexpr int NA_AUG = 18;
constexpr int NA_PAIRS = NA_AUG * NA_AUG;
constexpr int NA_EDGE_IN = POS_DIM + NA_PAIRS * NUM_RBF;
constexpr int NA_POLY = 6;

enum NaAtom { NA_N = 0, NA_CA = 1, NA_C = 2, NA_O = 3, NA_OP1 = 4, NA_OP2 = 5, NA_P = 6,
              NA_O5 = 7, NA_C5 = 8, NA_C4 = 9, NA_O4 = 10, NA_C3 = 11, NA_O3 = 12,
              NA_C2 = 13, NA_O2 = 14, NA_C1 = 15 };

__global__ void naAugmentK(const float* __restrict__ X,
                           const float* __restrict__ Xm,
                           const float* __restrict__ protM,
                           const float* __restrict__ naM,
                           int L, float* __restrict__ aug,
                           float* __restrict__ augM,
                           float* __restrict__ centre) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    const float* x = X + (size_t)i * NA_ATOMS * 3;
    float* a = aug + (size_t)i * NA_AUG * 3;
    for (int s = 0; s < NA_ATOMS; ++s)
        for (int k = 0; k < 3; ++k) a[s * 3 + k] = x[s * 3 + k];
    for (int s = 0; s < NA_ATOMS; ++s) augM[(size_t)i * NA_AUG + s] = Xm[(size_t)i * NA_ATOMS + s];

    auto virt = [&](const float* p, const float* q, const float* r,
                    float wa, float wb, float wc, float* o) {
        float b[3], c[3], cr[3];
        for (int k = 0; k < 3; ++k) { b[k] = q[k] - p[k]; c[k] = r[k] - q[k]; }
        cr[0] = b[1]*c[2]-b[2]*c[1]; cr[1] = b[2]*c[0]-b[0]*c[2]; cr[2] = b[0]*c[1]-b[1]*c[0];
        for (int k = 0; k < 3; ++k) o[k] = wa*cr[k] + wb*b[k] + wc*c[k] + q[k];
    };
    virt(x + NA_N*3, x + NA_CA*3, x + NA_C*3,
         -0.58273431f, 0.56802827f, -0.54067466f, a + 16*3);

    virt(x + NA_O4*3, x + NA_C1*3, x + NA_C2*3,
         -0.56967352f, 0.51055973f, -0.53122153f, a + 17*3);
    augM[(size_t)i * NA_AUG + 16] = protM[i];
    augM[(size_t)i * NA_AUG + 17] = naM[i];
    for (int k = 0; k < 3; ++k)
        centre[(size_t)i * 3 + k] = x[NA_CA*3 + k] + x[NA_C1*3 + k];
}

__global__ void naEdgeK(const float* __restrict__ aug, const float* __restrict__ augM,
                        const int* __restrict__ E_idx, const int* __restrict__ R_idx,
                        const int* __restrict__ chain,
                        const float* __restrict__ Wpos, const float* __restrict__ Bpos,
                        const float* __restrict__ Wedge,
                        const float* __restrict__ g, const float* __restrict__ b,
                        int L, int K, float* __restrict__ out) {
    int e = blockIdx.x;
    if (e >= L * K) return;
    int i = e / K, j = E_idx[e];
    extern __shared__ float feat[];

    int offset = R_idx[i] - R_idx[j];
    int same = (chain[i] == chain[j]) ? 1 : 0;
    int d = offset + MAX_REL;
    d = d < 0 ? 0 : (d > 2 * MAX_REL ? 2 * MAX_REL : d);
    d = same ? d : (2 * MAX_REL + 1);
    for (int c = threadIdx.x; c < POS_DIM; c += blockDim.x)
        feat[c] = Wpos[(size_t)c * POS_ONEHOT + d] + Bpos[c];

    for (int p = threadIdx.x; p < NA_PAIRS; p += blockDim.x) {
        int ai = p / NA_AUG, aj = p % NA_AUG;
        const float* u = aug + ((size_t)i * NA_AUG + ai) * 3;
        const float* v = aug + ((size_t)j * NA_AUG + aj) * 3;
        float dx = u[0]-v[0], dy = u[1]-v[1], dz = u[2]-v[2];
        float m = augM[(size_t)i * NA_AUG + ai] * augM[(size_t)j * NA_AUG + aj];
        float* slot = feat + POS_DIM + p * NUM_RBF;
        rbf(sqrtf(dx*dx + dy*dy + dz*dz + DIST_EPS), slot);
        for (int t = 0; t < NUM_RBF; ++t) slot[t] *= m;
    }
    __syncthreads();
    float* h = feat + NA_EDGE_IN;
    linearInto(Wedge, nullptr, feat, h, NA_EDGE_IN, HIDDEN);
    __syncthreads();
    layerNormInto(h, g, b, HIDDEN);
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        out[(size_t)e * HIDDEN + c] = h[c];
}

__global__ void naNodeK(const int* __restrict__ poly, const float* __restrict__ W,
                        const float* __restrict__ g, const float* __restrict__ b,
                        int L, float* __restrict__ out) {
    int i = blockIdx.x;
    if (i >= L) return;
    __shared__ float hot[NA_POLY], h[HIDDEN];
    for (int c = threadIdx.x; c < NA_POLY; c += blockDim.x) hot[c] = 0.f;
    __syncthreads();
    if (threadIdx.x == 0) { int t = poly[i]; hot[(t < 0 || t >= NA_POLY) ? NA_POLY-1 : t] = 1.f; }
    __syncthreads();
    linearInto(W, nullptr, hot, h, NA_POLY, HIDDEN);
    __syncthreads();
    layerNormInto(h, g, b, HIDDEN);
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) out[(size_t)i * HIDDEN + c] = h[c];
}

__global__ void naSampleStepK(const float* __restrict__ stackLast,
                              const float* __restrict__ Wout, const float* __restrict__ bout,
                              const float* __restrict__ Ws, const int* __restrict__ chainMask,
                              const int* __restrict__ Strue, const int* __restrict__ poly,
                              const float* __restrict__ uniforms, int greedy,
                              float temperature, int t, int L, int B,
                              int* __restrict__ Sout, float* __restrict__ hS) {
    int b = blockIdx.x;
    if (b >= B) return;
    const int VOCAB33 = 33;
    __shared__ float lg[33];
    __shared__ int pick;
    const float* hv = stackLast + ((size_t)b * L + t) * HIDDEN;
    for (int v = threadIdx.x; v < VOCAB33; v += blockDim.x) {
        float acc = bout[v];
        const float* w = Wout + (size_t)v * HIDDEN;
        for (int c = 0; c < HIDDEN; ++c) acc += w[c] * hv[c];
        lg[v] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (!chainMask[t]) {
            pick = Strue[t];
        } else {
            int lo = 0, hi = 20;
            if (poly[t] == 1) { lo = 21; hi = 25; }
            else if (poly[t] == 2) { lo = 26; hi = 30; }
            float best = -1e30f;
            for (int v = lo; v < hi; ++v) best = fmaxf(best, lg[v] / temperature);
            float sum = 0.f, p[33];
            for (int v = lo; v < hi; ++v) { p[v] = expf(lg[v] / temperature - best); sum += p[v]; }
            int sel = lo;
            if (greedy) {
                float top = -1.f;
                for (int v = lo; v < hi; ++v) if (p[v] > top) { top = p[v]; sel = v; }
            } else {
                float u = uniforms[(size_t)t * B + b], c = 0.f;
                for (int v = lo; v < hi; ++v) { c += p[v] / sum; if (u <= c) { sel = v; break; } }
            }
            pick = sel;
        }
        Sout[b] = pick;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        hS[((size_t)b * L + t) * HIDDEN + c] = Ws[(size_t)pick * HIDDEN + c];
}

}
