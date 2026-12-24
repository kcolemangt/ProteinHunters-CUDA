

#pragma once
#include "encoder.cuh"

namespace mpnn {

constexpr int DEC_LAYERS = 3;
constexpr int DEC_IN = HIDDEN + 3 * HIDDEN;
constexpr int VOCAB = 21;

struct DecWeights {
    const float *W1, *b1, *W2, *b2, *W3, *b3;
    const float *n1g, *n1b, *n2g, *n2b;
    const float *ffW1, *ffb1, *ffW2, *ffb2;
};

__global__ void decStepK(const float* __restrict__ hVlayer,
                         const float* __restrict__ hVenc,
                         const float* __restrict__ hE,
                         const float* __restrict__ hS,
                         const int* __restrict__ E_idx,
                         const float* __restrict__ maskBw,
                         const float* __restrict__ maskFw,
                         DecWeights w, int t, int L, int K, int B,
                         float* __restrict__ outStack) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float ev[DEC_IN], t1[HIDDEN], t2[HIDDEN], acc[HIDDEN], node[HIDDEN], ff[FF_DIM];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) acc[c] = 0.f;
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        int j = E_idx[(size_t)t * K + k];
        float bw = maskBw[((size_t)b * L + t) * K + k];
        float fw = maskFw[((size_t)b * L + t) * K + k];
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
            float e = hE[((size_t)t * K + k) * HIDDEN + c];
            float s = hS[((size_t)b * L + j) * HIDDEN + c];
            float vl = hVlayer[((size_t)b * L + j) * HIDDEN + c];
            float ve = hVenc[(size_t)j * HIDDEN + c];
            ev[c] = hVlayer[((size_t)b * L + t) * HIDDEN + c];
            ev[HIDDEN + c]     = bw * e  + fw * e;
            ev[2 * HIDDEN + c] = bw * s;
            ev[3 * HIDDEN + c] = bw * vl + fw * ve;
        }
        __syncthreads();
        linearInto(w.W1, w.b1, ev, t1, DEC_IN, HIDDEN); __syncthreads();
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t1[c] = gelu(t1[c]);
        __syncthreads();
        linearInto(w.W2, w.b2, t1, t2, HIDDEN, HIDDEN); __syncthreads();
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t2[c] = gelu(t2[c]);
        __syncthreads();
        linearInto(w.W3, w.b3, t2, t1, HIDDEN, HIDDEN); __syncthreads();
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) acc[c] += t1[c];
        __syncthreads();
    }

    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        node[c] = hVlayer[((size_t)b * L + t) * HIDDEN + c] + acc[c] / MESSAGE_SCALE;
    __syncthreads();
    layerNormInto(node, w.n1g, w.n1b, HIDDEN);
    linearInto(w.ffW1, w.ffb1, node, ff, HIDDEN, FF_DIM); __syncthreads();
    for (int c = threadIdx.x; c < FF_DIM; c += blockDim.x) ff[c] = gelu(ff[c]);
    __syncthreads();
    linearInto(w.ffW2, w.ffb2, ff, t1, FF_DIM, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) node[c] += t1[c];
    __syncthreads();
    layerNormInto(node, w.n2g, w.n2b, HIDDEN);

    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        outStack[((size_t)b * L + t) * HIDDEN + c] = node[c];
}

__global__ void logitsK(const float* __restrict__ hVt, const float* __restrict__ W,
                        const float* __restrict__ b, float temperature, int B,
                        float* __restrict__ probs) {
    int i = blockIdx.x;
    if (i >= B) return;
    __shared__ float lg[VOCAB];
    for (int v = threadIdx.x; v < VOCAB; v += blockDim.x) {
        float acc = b[v];
        const float* w = W + (size_t)v * HIDDEN;
        for (int c = 0; c < HIDDEN; ++c) acc += w[c] * hVt[(size_t)i * HIDDEN + c];
        lg[v] = acc;
    }
    __syncthreads();
    if (threadIdx.x) return;
    float hi = -1e30f;
    for (int v = 0; v < 20; ++v) hi = fmaxf(hi, lg[v] / temperature);
    float sum = 0.f;
    for (int v = 0; v < 20; ++v) { float e = expf(lg[v] / temperature - hi); probs[(size_t)i * 20 + v] = e; sum += e; }
    for (int v = 0; v < 20; ++v) probs[(size_t)i * 20 + v] /= sum;
}

__global__ void decMsgK(const float* __restrict__ hVlayer, const float* __restrict__ hVenc,
                        const float* __restrict__ hE, const float* __restrict__ hS,
                        const int* __restrict__ E_idx, const float* __restrict__ maskBw,
                        const float* __restrict__ maskFw, DecWeights w,
                        int t, int L, int K, int B, float* __restrict__ msg) {
    int bk = blockIdx.x;
    int b = bk / K, k = bk % K;
    if (b >= B) return;
    int j = E_idx[(size_t)t * K + k];
    float bw = maskBw[((size_t)b * L + t) * K + k];
    float fw = maskFw[((size_t)b * L + t) * K + k];
    __shared__ float ev[DEC_IN], t1[HIDDEN], t2[HIDDEN];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        ev[c]              = hVlayer[((size_t)b * L + t) * HIDDEN + c];
        ev[HIDDEN + c]     = hE[((size_t)t * K + k) * HIDDEN + c];
        ev[2 * HIDDEN + c] = bw * hS[((size_t)b * L + j) * HIDDEN + c];
        ev[3 * HIDDEN + c] = bw * hVlayer[((size_t)b * L + j) * HIDDEN + c]
                           + fw * hVenc[(size_t)j * HIDDEN + c];
    }
    __syncthreads();
    linearInto(w.W1, w.b1, ev, t1, DEC_IN, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t1[c] = gelu(t1[c]);
    __syncthreads();
    linearInto(w.W2, w.b2, t1, t2, HIDDEN, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) t2[c] = gelu(t2[c]);
    __syncthreads();
    linearInto(w.W3, w.b3, t2, t1, HIDDEN, HIDDEN); __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        msg[((size_t)b * K + k) * HIDDEN + c] = t1[c];
}

__global__ void decReduceK(const float* __restrict__ msg, const float* __restrict__ hVlayer,
                           DecWeights w, int t, int L, int K, int B,
                           float* __restrict__ outStack) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float node[HIDDEN], ff[FF_DIM], t1[HIDDEN];
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += msg[((size_t)b * K + k) * HIDDEN + c];
        node[c] = hVlayer[((size_t)b * L + t) * HIDDEN + c] + acc / MESSAGE_SCALE;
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
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        outStack[((size_t)b * L + t) * HIDDEN + c] = node[c];
}

__global__ void sampleStepK(const float* __restrict__ stackLast, const float* __restrict__ Wout,
                            const float* __restrict__ bout, const float* __restrict__ Ws,
                            const int* __restrict__ chainMask, const int* __restrict__ Strue,
                            const float* __restrict__ uniforms, int greedy,
                            const int* __restrict__ omitMask,
                            const float* __restrict__ biasAA,
                            float temperature, int t, int L, int B,
                            int* __restrict__ Sout, float* __restrict__ hS,
                            float* __restrict__ sequenceLogProb) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float lg[VOCAB];
    __shared__ int pick;
    const float* hv = stackLast + ((size_t)b * L + t) * HIDDEN;
    for (int v = threadIdx.x; v < VOCAB; v += blockDim.x) {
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

            float hi = -1e30f;
            for (int v = 0; v < 20; ++v)
                if (!omitMask[v]) hi = fmaxf(hi, (lg[v] + biasAA[v]) / temperature);
            float sum = 0.f, p[20];
            for (int v = 0; v < 20; ++v) {
                p[v] = omitMask[v] ? 0.f : expf((lg[v] + biasAA[v]) / temperature - hi);
                sum += p[v];
            }
            int best = 19;
            if (greedy) {
                float top = -1.f;
                for (int v = 0; v < 20; ++v) if (p[v] > top) { top = p[v]; best = v; }
            } else {
                float u = uniforms[(size_t)t * B + b], c = 0.f;
                for (int v = 0; v < 20; ++v) { c += p[v] / sum; if (u <= c) { best = v; break; } }
            }
            pick = best;
            if (sequenceLogProb) {
                // LigandMPNN confidence uses the original logits, including X.
                float maximum = lg[0];
                for (int v = 1; v < VOCAB; ++v) maximum = fmaxf(maximum, lg[v]);
                float partition = 0.f;
                for (int v = 0; v < VOCAB; ++v) partition += expf(lg[v] - maximum);
                sequenceLogProb[b] += lg[pick] - maximum - logf(partition);
            }
        }
        Sout[b] = pick;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        hS[((size_t)b * L + t) * HIDDEN + c] = Ws[(size_t)pick * HIDDEN + c];
}

}
