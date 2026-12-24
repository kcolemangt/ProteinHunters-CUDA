

#pragma once
#include "featurise.cuh"

namespace mpnn {

constexpr int ENC_LAYERS = 3;
constexpr int MSG_IN = 3 * HIDDEN;
constexpr int FF_DIM = HIDDEN * 4;
constexpr float MESSAGE_SCALE = 30.f;

__device__ inline float gelu(float x) {

    return 0.5f * x * (1.f + erff(x * 0.70710678118654752f));
}

__device__ inline void linearInto(const float* __restrict__ W, const float* __restrict__ b,
                                  const float* __restrict__ in, float* __restrict__ out,
                                  int cin, int cout) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    for (int c = warp; c < cout; c += warps) {
        const float* w = W + (size_t)c * cin;
        float acc = 0.f;
        for (int t = lane; t < cin; t += 32) acc += w[t] * in[t];
        #pragma unroll
        for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) out[c] = acc + (b ? b[c] : 0.f);
    }
}

__device__ inline void layerNormInto(float* __restrict__ x, const float* __restrict__ g,
                                     const float* __restrict__ b, int n) {
    __shared__ float mean, inv;
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (int c = 0; c < n; ++c) m += x[c];
        m /= n;
        float v = 0.f;
        for (int c = 0; c < n; ++c) { float z = x[c] - m; v += z * z; }
        mean = m; inv = rsqrtf(v / n + 1e-5f);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < n; c += blockDim.x) x[c] = (x[c] - mean) * inv * g[c] + b[c];
    __syncthreads();
}

struct EncWeights {
    const float *W1, *b1, *W2, *b2, *W3, *b3;
    const float *W11, *b11, *W12, *b12, *W13, *b13;
    const float *n1g, *n1b, *n2g, *n2b, *n3g, *n3b;
    const float *ffW1, *ffb1, *ffW2, *ffb2;
};

__global__ void encNodeK(const float* __restrict__ h_V, const float* __restrict__ h_E,
                         const int* __restrict__ E_idx, const float* __restrict__ maskAttend,
                         const float* __restrict__ maskV, EncWeights w, int L, int K,
                         float* __restrict__ out) {
    int i = blockIdx.x;
    if (i >= L) return;
    __shared__ float ev[MSG_IN], t1[HIDDEN], t2[HIDDEN], acc[HIDDEN], node[HIDDEN], ff[FF_DIM];

    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) acc[c] = 0.f;
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        int j = E_idx[(size_t)i * K + k];
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
            ev[c] = h_V[(size_t)i * HIDDEN + c];
            ev[HIDDEN + c] = h_E[((size_t)i * K + k) * HIDDEN + c];
            ev[2 * HIDDEN + c] = h_V[(size_t)j * HIDDEN + c];
        }
        __syncthreads();
        linearInto(w.W1, w.b1, ev, t1, MSG_IN, HIDDEN); __syncthreads();
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t1[c] = gelu(t1[c]);
        __syncthreads();
        linearInto(w.W2, w.b2, t1, t2, HIDDEN, HIDDEN); __syncthreads();
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t2[c] = gelu(t2[c]);
        __syncthreads();
        linearInto(w.W3, w.b3, t2, t1, HIDDEN, HIDDEN); __syncthreads();
        float m = maskAttend[(size_t)i * K + k];
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) acc[c] += m * t1[c];
        __syncthreads();
    }

    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        node[c] = h_V[(size_t)i * HIDDEN + c] + acc[c] / MESSAGE_SCALE;
    __syncthreads();
    layerNormInto(node, w.n1g, w.n1b, HIDDEN);

    linearInto(w.ffW1, w.ffb1, node, ff, HIDDEN, FF_DIM); __syncthreads();
    for (int c = threadIdx.x; c < FF_DIM; c += blockDim.x) ff[c] = gelu(ff[c]);
    __syncthreads();
    linearInto(w.ffW2, w.ffb2, ff, t1, FF_DIM, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) node[c] += t1[c];
    __syncthreads();
    layerNormInto(node, w.n2g, w.n2b, HIDDEN);

    float mv = maskV[i];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        out[(size_t)i * HIDDEN + c] = mv * node[c];
}

__global__ void encMsgK(const float* __restrict__ h_V, const float* __restrict__ h_E,
                        const int* __restrict__ E_idx, const float* __restrict__ maskAttend,
                        EncWeights w, int L, int K, float* __restrict__ msg) {
    int e = blockIdx.x;
    if (e >= L * K) return;
    int i = e / K, k = e % K, j = E_idx[e];
    __shared__ float ev[MSG_IN], t1[HIDDEN], t2[HIDDEN];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        ev[c]              = h_V[(size_t)i * HIDDEN + c];
        ev[HIDDEN + c]     = h_E[(size_t)e * HIDDEN + c];
        ev[2 * HIDDEN + c] = h_V[(size_t)j * HIDDEN + c];
    }
    __syncthreads();
    linearInto(w.W1, w.b1, ev, t1, MSG_IN, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t1[c] = gelu(t1[c]);
    __syncthreads();
    linearInto(w.W2, w.b2, t1, t2, HIDDEN, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t2[c] = gelu(t2[c]);
    __syncthreads();
    linearInto(w.W3, w.b3, t2, t1, HIDDEN, HIDDEN); __syncthreads();
    float m = maskAttend[e];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        msg[(size_t)e * HIDDEN + c] = m * t1[c];
}

__global__ void encReduceK(const float* __restrict__ msg, const float* __restrict__ h_V,
                           const float* __restrict__ maskV, EncWeights w, int L, int K,
                           float* __restrict__ out) {
    int i = blockIdx.x;
    if (i >= L) return;
    __shared__ float node[HIDDEN], ff[FF_DIM], t1[HIDDEN];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += msg[((size_t)i * K + k) * HIDDEN + c];
        node[c] = h_V[(size_t)i * HIDDEN + c] + acc / MESSAGE_SCALE;
    }
    __syncthreads();
    layerNormInto(node, w.n1g, w.n1b, HIDDEN);
    linearInto(w.ffW1, w.ffb1, node, ff, HIDDEN, FF_DIM); __syncthreads();
    for (int c = threadIdx.x; c < FF_DIM; c += blockDim.x) ff[c] = gelu(ff[c]);
    __syncthreads();
    linearInto(w.ffW2, w.ffb2, ff, t1, FF_DIM, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) node[c] += t1[c];
    __syncthreads();
    layerNormInto(node, w.n2g, w.n2b, HIDDEN);
    float mv = maskV[i];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        out[(size_t)i * HIDDEN + c] = mv * node[c];
}

__global__ void encEdgeK(const float* __restrict__ h_V, const float* __restrict__ h_E,
                         const int* __restrict__ E_idx, EncWeights w, int L, int K,
                         float* __restrict__ out) {
    int e = blockIdx.x;
    if (e >= L * K) return;
    int i = e / K, j = E_idx[e];
    __shared__ float ev[MSG_IN], t1[HIDDEN], t2[HIDDEN], edge[HIDDEN];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        ev[c] = h_V[(size_t)i * HIDDEN + c];
        ev[HIDDEN + c] = h_E[(size_t)e * HIDDEN + c];
        ev[2 * HIDDEN + c] = h_V[(size_t)j * HIDDEN + c];
    }
    __syncthreads();
    linearInto(w.W11, w.b11, ev, t1, MSG_IN, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t1[c] = gelu(t1[c]);
    __syncthreads();
    linearInto(w.W12, w.b12, t1, t2, HIDDEN, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t2[c] = gelu(t2[c]);
    __syncthreads();
    linearInto(w.W13, w.b13, t2, t1, HIDDEN, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        edge[c] = h_E[(size_t)e * HIDDEN + c] + t1[c];
    __syncthreads();
    layerNormInto(edge, w.n3g, w.n3b, HIDDEN);
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        out[(size_t)e * HIDDEN + c] = edge[c];
}

}
