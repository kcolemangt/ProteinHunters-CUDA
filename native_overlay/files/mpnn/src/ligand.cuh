

#pragma once
#include "encoder.cuh"

namespace mpnn {

constexpr int ELEMENTS = 120, GROUPS = 19, PERIODS = 8;
constexpr int TYPE_IN = ELEMENTS + GROUPS + PERIODS;
constexpr int TYPE_DIM = 64;
constexpr int NODE_IN = 5 * NUM_RBF + TYPE_DIM + 4;

__global__ void ligandNodeK(const float* __restrict__ atoms,
                            const float* __restrict__ Y,
                            const int* __restrict__ Yt,
                            const int* __restrict__ table,
                            const float* __restrict__ Wtype, const float* __restrict__ Btype,
                            const float* __restrict__ Wdown, const float* __restrict__ Bdown,
                            const float* __restrict__ gNode, const float* __restrict__ bNode,
                            int L, int M, float* __restrict__ V) {
    int im = blockIdx.x;
    if (im >= L * M) return;
    int i = im / M, m = im % M;
    __shared__ float feat[NODE_IN], hot[TYPE_IN], h[HIDDEN];

    const float* n  = atoms + ((size_t)i * 5 + A_N) * 3;
    const float* ca = atoms + ((size_t)i * 5 + A_CA) * 3;
    const float* c  = atoms + ((size_t)i * 5 + A_C) * 3;
    const float* o  = atoms + ((size_t)i * 5 + A_O) * 3;
    const float* cb = atoms + ((size_t)i * 5 + A_CB) * 3;
    const float* y  = Y + ((size_t)i * M + m) * 3;

    if (threadIdx.x < 5) {
        const float* a = (threadIdx.x == 0) ? n : (threadIdx.x == 1) ? ca
                       : (threadIdx.x == 2) ? c : (threadIdx.x == 3) ? o : cb;
        float dx = a[0]-y[0], dy = a[1]-y[1], dz = a[2]-y[2];
        rbf(sqrtf(dx*dx + dy*dy + dz*dz + DIST_EPS), feat + threadIdx.x * NUM_RBF);
    }

    for (int t = threadIdx.x; t < TYPE_IN; t += blockDim.x) hot[t] = 0.f;
    __syncthreads();
    if (threadIdx.x == 0) {
        int e = Yt[(size_t)i * M + m];
        if (e < 0) e = 0;
        if (e >= ELEMENTS) e = ELEMENTS - 1;
        hot[e] = 1.f;
        int g = (e < 119) ? table[1 * 119 + e] : 0;
        int p = (e < 119) ? table[2 * 119 + e] : 0;
        hot[ELEMENTS + (g % GROUPS)] = 1.f;
        hot[ELEMENTS + GROUPS + (p % PERIODS)] = 1.f;
    }
    __syncthreads();
    linearInto(Wtype, Btype, hot, feat + 5 * NUM_RBF, TYPE_IN, TYPE_DIM);
    __syncthreads();

    if (threadIdx.x == 0) {
        float e1[3], e2[3], e3[3], v1[3], v2[3];
        for (int k = 0; k < 3; ++k) { v1[k] = n[k] - ca[k]; v2[k] = c[k] - ca[k]; }
        float l1 = rsqrtf(v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2] + 1e-12f);
        for (int k = 0; k < 3; ++k) e1[k] = v1[k] * l1;
        float dot = e1[0]*v2[0] + e1[1]*v2[1] + e1[2]*v2[2];
        float u2[3];
        for (int k = 0; k < 3; ++k) u2[k] = v2[k] - e1[k] * dot;
        float l2 = rsqrtf(u2[0]*u2[0]+u2[1]*u2[1]+u2[2]*u2[2] + 1e-12f);
        for (int k = 0; k < 3; ++k) e2[k] = u2[k] * l2;
        e3[0] = e1[1]*e2[2]-e1[2]*e2[1];
        e3[1] = e1[2]*e2[0]-e1[0]*e2[2];
        e3[2] = e1[0]*e2[1]-e1[1]*e2[0];
        float d[3] = {y[0]-ca[0], y[1]-ca[1], y[2]-ca[2]};
        float lx = e1[0]*d[0]+e1[1]*d[1]+e1[2]*d[2];
        float ly = e2[0]*d[0]+e2[1]*d[1]+e2[2]*d[2];
        float lz = e3[0]*d[0]+e3[1]*d[1]+e3[2]*d[2];
        float rxy = sqrtf(lx*lx + ly*ly + 1e-8f);
        float rxyz = sqrtf(lx*lx + ly*ly + lz*lz) + 1e-8f;
        float* f = feat + 5 * NUM_RBF + TYPE_DIM;
        f[0] = lx / rxy; f[1] = ly / rxy; f[2] = rxy / rxyz; f[3] = lz / rxyz;
    }
    __syncthreads();
    linearInto(Wdown, Bdown, feat, h, NODE_IN, HIDDEN);
    __syncthreads();
    layerNormInto(h, gNode, bNode, HIDDEN);
    for (int ch = threadIdx.x; ch < HIDDEN; ch += blockDim.x)
        V[(size_t)im * HIDDEN + ch] = h[ch];
}

__global__ void ligandYNodesK(const int* __restrict__ Yt, const int* __restrict__ table,
                              const float* __restrict__ Wy, const float* __restrict__ g,
                              const float* __restrict__ b, int L, int M,
                              float* __restrict__ out) {
    int im = blockIdx.x;
    if (im >= L * M) return;
    __shared__ float hot[TYPE_IN], h[HIDDEN];
    for (int t = threadIdx.x; t < TYPE_IN; t += blockDim.x) hot[t] = 0.f;
    __syncthreads();
    if (threadIdx.x == 0) {
        int e = Yt[im]; if (e < 0) e = 0; if (e >= ELEMENTS) e = ELEMENTS - 1;
        hot[e] = 1.f;
        hot[ELEMENTS + (((e < 119) ? table[119 + e] : 0) % GROUPS)] = 1.f;
        hot[ELEMENTS + GROUPS + (((e < 119) ? table[238 + e] : 0) % PERIODS)] = 1.f;
    }
    __syncthreads();
    linearInto(Wy, nullptr, hot, h, TYPE_IN, HIDDEN);
    __syncthreads();
    layerNormInto(h, g, b, HIDDEN);
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) out[(size_t)im * HIDDEN + c] = h[c];
}

__global__ void ligandYEdgesK(const float* __restrict__ Y, const float* __restrict__ Wy,
                              const float* __restrict__ g, const float* __restrict__ b,
                              int L, int M, float* __restrict__ out) {
    int e = blockIdx.x;
    if (e >= L * M * M) return;
    int i = e / (M * M), a = (e / M) % M, c2 = e % M;
    __shared__ float r[NUM_RBF], h[HIDDEN];
    if (threadIdx.x == 0) {
        const float* ya = Y + ((size_t)i * M + a) * 3;
        const float* yb = Y + ((size_t)i * M + c2) * 3;
        float dx = ya[0]-yb[0], dy = ya[1]-yb[1], dz = ya[2]-yb[2];
        rbf(sqrtf(dx*dx + dy*dy + dz*dz + DIST_EPS), r);
    }
    __syncthreads();
    linearInto(Wy, nullptr, r, h, NUM_RBF, HIDDEN);
    __syncthreads();
    layerNormInto(h, g, b, HIDDEN);
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) out[(size_t)e * HIDDEN + c] = h[c];
}

struct MsgWeights {
    const float *W1, *b1, *W2, *b2, *W3, *b3;
    const float *n1g, *n1b, *n2g, *n2b;
    const float *ffW1, *ffb1, *ffW2, *ffb2;
};

__global__ void msgLayerK(const float* __restrict__ hV, const float* __restrict__ hE,
                          const float* __restrict__ maskAttend, const float* __restrict__ maskV,
                          MsgWeights w, int N, int K, int eWidth,
                          float* __restrict__ out) {
    int i = blockIdx.x;
    if (i >= N) return;
    extern __shared__ float sh[];
    float* ev = sh;
    float* t1 = ev + HIDDEN + eWidth;
    float* t2 = t1 + HIDDEN;
    float* acc = t2 + HIDDEN;
    float* node = acc + HIDDEN;
    float* ff = node + HIDDEN;
    const int cin = HIDDEN + eWidth;

    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) acc[c] = 0.f;
    __syncthreads();
    for (int k = 0; k < K; ++k) {
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) ev[c] = hV[(size_t)i * HIDDEN + c];
        for (int c = threadIdx.x; c < eWidth; c += blockDim.x)
            ev[HIDDEN + c] = hE[((size_t)i * K + k) * eWidth + c];
        __syncthreads();
        linearInto(w.W1, w.b1, ev, t1, cin, HIDDEN); __syncthreads();
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t1[c] = gelu(t1[c]);
        __syncthreads();
        linearInto(w.W2, w.b2, t1, t2, HIDDEN, HIDDEN); __syncthreads();
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t2[c] = gelu(t2[c]);
        __syncthreads();
        linearInto(w.W3, w.b3, t2, t1, HIDDEN, HIDDEN); __syncthreads();
        float m = maskAttend ? maskAttend[(size_t)i * K + k] : 1.f;
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) acc[c] += m * t1[c];
        __syncthreads();
    }
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        node[c] = hV[(size_t)i * HIDDEN + c] + acc[c] / MESSAGE_SCALE;
    __syncthreads();
    layerNormInto(node, w.n1g, w.n1b, HIDDEN);
    linearInto(w.ffW1, w.ffb1, node, ff, HIDDEN, FF_DIM); __syncthreads();
    for (int c = threadIdx.x; c < FF_DIM; c += blockDim.x) ff[c] = gelu(ff[c]);
    __syncthreads();
    linearInto(w.ffW2, w.ffb2, ff, t1, FF_DIM, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) node[c] += t1[c];
    __syncthreads();
    layerNormInto(node, w.n2g, w.n2b, HIDDEN);
    float mv = maskV ? maskV[i] : 1.f;
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        out[(size_t)i * HIDDEN + c] = mv * node[c];
}

__global__ void fuseContextK(float* __restrict__ hV, const float* __restrict__ hVC,
                             const float* __restrict__ Wvc, const float* __restrict__ g,
                             const float* __restrict__ b, int L) {
    int i = blockIdx.x;
    if (i >= L) return;
    __shared__ float h[HIDDEN];
    linearInto(Wvc, nullptr, hVC + (size_t)i * HIDDEN, h, HIDDEN, HIDDEN);
    __syncthreads();
    layerNormInto(h, g, b, HIDDEN);
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        hV[(size_t)i * HIDDEN + c] += h[c];
}

}
