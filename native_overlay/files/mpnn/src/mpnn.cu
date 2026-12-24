

#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <random>
#include <ctime>
#include <algorithm>
#include <stdexcept>
#include "decoder.cuh"
#include "pdb.cuh"
#include "ligand.cuh"
#include "na.cuh"
#include "weights.cuh"

using namespace mpnn;
static const char* AA = "ACDEFGHIKLMNPQRSTVWY";

static const char* AA33 = "ARNDCQEGHILKMFPSTWYVXacgtxbdhuy-+";

class RequestWorkspace {
    std::vector<void*> buffers;
    std::vector<cudaEvent_t> events;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

public:
    RequestWorkspace() = default;
    RequestWorkspace(const RequestWorkspace&) = delete;
    RequestWorkspace& operator=(const RequestWorkspace&) = delete;

    template <typename T>
    void allocate(T** buffer, size_t bytes) {
        buffers.push_back(nullptr);
        check(cudaMalloc(&buffers.back(), bytes));
        *buffer = static_cast<T*>(buffers.back());
    }

    void createEvent(cudaEvent_t* event) {
        events.push_back(nullptr);
        check(cudaEventCreate(&events.back()));
        *event = events.back();
    }

    ~RequestWorkspace() {
        for (auto buffer : buffers) if (buffer) cudaFree(buffer);
        for (auto event : events) if (event) cudaEventDestroy(event);
    }
};

static std::vector<float> readF(const std::string& p, size_t n) {
    std::vector<float> v(n); FILE* f = fopen(p.c_str(), "rb");
    if (!f || fread(v.data(), 4, n, f) != n) { fprintf(stderr, "cf-mpnn: read %s\n", p.c_str()); exit(1); }
    fclose(f); return v;
}
__global__ void applyLinK(const float* in, const float* W, const float* b, int n, int cin,
                          int cout, float* out) {
    int i = blockIdx.x;
    for (int c = threadIdx.x; c < cout; c += blockDim.x) {
        float acc = b ? b[c] : 0.f;
        const float* w = W + (size_t)c * cin;
        for (int t = 0; t < cin; ++t) acc += w[t] * in[(size_t)i * cin + t];
        out[(size_t)i * cout + c] = acc;
    }
}

__global__ void writeHsK(float* hS, const float* Ws, const int* S, int b, int t, int L) {
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x)
        hS[((size_t)b * L + t) * HIDDEN + c] = Ws[(size_t)S[b] * HIDDEN + c];
}

__global__ void applyWeK2(const float* E, const float* W, const float* b, float* out) {
    int e = blockIdx.x;
    for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
        float acc = b[c];
        const float* w = W + (size_t)c * HIDDEN;
        const float* in = E + (size_t)e * HIDDEN;
        for (int t = 0; t < HIDDEN; ++t) acc += w[t] * in[t];
        out[(size_t)e * HIDDEN + c] = acc;
    }
}

static float runEncode(const Backbone& bb, const Weights& w, int K,
                       std::vector<int>& idxOut, std::vector<float>& hVOut,
                       std::vector<float>& hEOut) {
    RequestWorkspace workspace;
    const int L = bb.L, H = HIDDEN;
    std::vector<float> atoms((size_t)L * 5 * 3), maskF(L);
    for (int i = 0; i < L; ++i) {
        maskF[i] = (float)bb.mask[i];
        for (int a = 0; a < 4; ++a) for (int k = 0; k < 3; ++k)
            atoms[((size_t)i * 5 + a) * 3 + k] = bb.X[((size_t)i * 4 + a) * 3 + k];
        const float* n = &bb.X[(size_t)i * 12 + 0];
        const float* ca = &bb.X[(size_t)i * 12 + 3];
        const float* c = &bb.X[(size_t)i * 12 + 6];
        float u[3], v[3], cr[3];
        for (int k = 0; k < 3; ++k) { u[k] = ca[k] - n[k]; v[k] = c[k] - ca[k]; }
        cr[0] = u[1]*v[2]-u[2]*v[1]; cr[1] = u[2]*v[0]-u[0]*v[2]; cr[2] = u[0]*v[1]-u[1]*v[0];
        for (int k = 0; k < 3; ++k)
            atoms[((size_t)i * 5 + 4) * 3 + k] =
                -0.58273431f*cr[k] + 0.56802827f*u[k] - 0.54067466f*v[k] + ca[k];
    }
    std::vector<float> ca(L * 3);
    for (int i = 0; i < L; ++i) for (int k = 0; k < 3; ++k) ca[i*3+k] = atoms[((size_t)i*5+1)*3+k];

    float *dAtoms, *dCa, *dMask, *dD, *dEfeat, *dHV, *dHV2, *dHE, *dHE2, *dMA;
    int *dIdx, *dR, *dC;
    workspace.allocate(&dAtoms, atoms.size()*4); cudaMemcpy(dAtoms, atoms.data(), atoms.size()*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dCa, ca.size()*4);       cudaMemcpy(dCa, ca.data(), ca.size()*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dMask, L*4);             cudaMemcpy(dMask, maskF.data(), L*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dR, L*4);                cudaMemcpy(dR, bb.R_idx.data(), L*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dC, L*4);                cudaMemcpy(dC, bb.chainLabel.data(), L*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dIdx, (size_t)L*K*4);
    workspace.allocate(&dD, (size_t)L*K*4);
    workspace.allocate(&dEfeat, (size_t)L*K*H*4);
    workspace.allocate(&dHV, (size_t)L*H*4);  cudaMemset(dHV, 0, (size_t)L*H*4);
    workspace.allocate(&dHV2, (size_t)L*H*4);
    workspace.allocate(&dHE, (size_t)L*K*H*4);
    workspace.allocate(&dHE2, (size_t)L*K*H*4);
    workspace.allocate(&dMA, (size_t)L*K*4);
    float* dEncMsg; workspace.allocate(&dEncMsg, (size_t)L*K*HIDDEN*4);

    cudaEvent_t e0, e1; workspace.createEvent(&e0); workspace.createEvent(&e1);
    cudaDeviceSynchronize(); cudaEventRecord(e0);
    knnK<<<L, 256, L * sizeof(float)>>>(dCa, dMask, L, K, dIdx, dD);
    edgeFeaturesK<<<L*K, 128>>>(dAtoms, dIdx, dR, dC,
        w.at("features.embeddings.linear.weight"), w.at("features.embeddings.linear.bias"),
        w.at("features.edge_embedding.weight"),
        w.at("features.norm_edges.weight"), w.at("features.norm_edges.bias"), L, K, dEfeat);
    applyWeK2<<<L*K, 128>>>(dEfeat, w.at("W_e.weight"), w.at("W_e.bias"), dHE);
    cudaMemcpy(idxOut.data(), dIdx, (size_t)L*K*4, cudaMemcpyDeviceToHost);
    std::vector<float> ma((size_t)L*K);
    for (int i = 0; i < L; ++i) for (int k = 0; k < K; ++k)
        ma[(size_t)i*K+k] = maskF[i] * maskF[idxOut[(size_t)i*K+k]];
    cudaMemcpy(dMA, ma.data(), ma.size()*4, cudaMemcpyHostToDevice);
    for (int l = 0; l < ENC_LAYERS; ++l) {
        std::string p = "encoder_layers." + std::to_string(l) + ".";
        EncWeights ew{w.at(p+"W1.weight"), w.at(p+"W1.bias"), w.at(p+"W2.weight"), w.at(p+"W2.bias"),
                      w.at(p+"W3.weight"), w.at(p+"W3.bias"),
                      w.at(p+"W11.weight"), w.at(p+"W11.bias"), w.at(p+"W12.weight"), w.at(p+"W12.bias"),
                      w.at(p+"W13.weight"), w.at(p+"W13.bias"),
                      w.at(p+"norm1.weight"), w.at(p+"norm1.bias"),
                      w.at(p+"norm2.weight"), w.at(p+"norm2.bias"),
                      w.at(p+"norm3.weight"), w.at(p+"norm3.bias"),
                      w.at(p+"dense.W_in.weight"), w.at(p+"dense.W_in.bias"),
                      w.at(p+"dense.W_out.weight"), w.at(p+"dense.W_out.bias")};
        encMsgK<<<L*K, 128>>>(dHV, dHE, dIdx, dMA, ew, L, K, dEncMsg);
        encReduceK<<<L, 128>>>(dEncMsg, dHV, dMask, ew, L, K, dHV2);
        cudaMemcpy(dHV, dHV2, (size_t)L*H*4, cudaMemcpyDeviceToDevice);
        encEdgeK<<<L*K, 128>>>(dHV, dHE, dIdx, ew, L, K, dHE2);
        cudaMemcpy(dHE, dHE2, (size_t)L*K*H*4, cudaMemcpyDeviceToDevice);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    cudaMemcpy(hVOut.data(), dHV, (size_t)L*H*4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hEOut.data(), dHE, (size_t)L*K*H*4, cudaMemcpyDeviceToHost);
    return ms;
}

static int runOnce(const std::string& pdbPath, const std::string& designChains,
                   const Weights& w, int samples, int seed, float temperature,
                   bool greedy, const std::string& orderFile, bool quiet,
                   const std::string& omit, const std::string& periodicFile,
                   const std::string& biasSpec, const std::string& fixedSpec, bool scored);

static int runNaOnce(const std::string& pdbPath, const std::string& designChains,
                     const Weights& w, int samples, int seed, float temperature,
                     bool greedy, const std::string& orderFile, bool quiet);

static mpnn::MsgWeights msgW(const Weights& w, const std::string& p) {
    return {w.at(p+"W1.weight"), w.at(p+"W1.bias"), w.at(p+"W2.weight"), w.at(p+"W2.bias"),
            w.at(p+"W3.weight"), w.at(p+"W3.bias"),
            w.at(p+"norm1.weight"), w.at(p+"norm1.bias"),
            w.at(p+"norm2.weight"), w.at(p+"norm2.bias"),
            w.at(p+"dense.W_in.weight"), w.at(p+"dense.W_in.bias"),
            w.at(p+"dense.W_out.weight"), w.at(p+"dense.W_out.bias")};
}

__global__ void linAnyK(const float* __restrict__ in, const float* __restrict__ W,
                        const float* __restrict__ b, int cin, int cout,
                        float* __restrict__ out) {
    const int i = blockIdx.x, lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const float* x = in + (size_t)i * cin;
    for (int c = warp; c < cout; c += warps) {
        const float* w = W + (size_t)c * cin;
        float acc = 0.f;
        for (int t = lane; t < cin; t += 32) acc += w[t] * x[t];
        #pragma unroll
        for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) out[(size_t)i * cout + c] = acc + (b ? b[c] : 0.f);
    }
}
__global__ void catTwoK(const float* a, const float* b, int w1, int w2, float* out) {
    int i = blockIdx.x;
    for (int c = threadIdx.x; c < w1; c += blockDim.x) out[(size_t)i*(w1+w2)+c] = a[(size_t)i*w1+c];
    for (int c = threadIdx.x; c < w2; c += blockDim.x) out[(size_t)i*(w1+w2)+w1+c] = b[(size_t)i*w2+c];
}

static float runLigandEncode(const Backbone& bb, const Weights& w, int K, int M,
                             const int* periodic, std::vector<int>& idxOut,
                             std::vector<float>& hVOut, std::vector<float>& hEOut) {
    RequestWorkspace workspace;
    const int L = bb.L, H = HIDDEN;
    std::vector<float> atoms((size_t)L*5*3), maskF(L), cb((size_t)L*3), ca((size_t)L*3);
    for (int i = 0; i < L; ++i) {
        maskF[i] = (float)bb.mask[i];
        for (int a = 0; a < 4; ++a) for (int k = 0; k < 3; ++k)
            atoms[((size_t)i*5+a)*3+k] = bb.X[((size_t)i*4+a)*3+k];
        const float* n=&bb.X[(size_t)i*12+0]; const float* c1=&bb.X[(size_t)i*12+3];
        const float* c2=&bb.X[(size_t)i*12+6];
        float u[3], v[3], cr[3];
        for (int k=0;k<3;++k){u[k]=c1[k]-n[k]; v[k]=c2[k]-c1[k]; ca[(size_t)i*3+k]=c1[k];}
        cr[0]=u[1]*v[2]-u[2]*v[1]; cr[1]=u[2]*v[0]-u[0]*v[2]; cr[2]=u[0]*v[1]-u[1]*v[0];
        for (int k=0;k<3;++k) {
            float x = -0.58273431f*cr[k] + 0.56802827f*u[k] - 0.54067466f*v[k] + c1[k];
            atoms[((size_t)i*5+4)*3+k] = x; cb[(size_t)i*3+k] = x;
        }
    }
    std::vector<float> Y, Ym; std::vector<int> Yt;
    nearestLigand(bb, cb, M, Y, Yt, Ym);

    float *dA,*dCa,*dMask,*dD,*dEf,*dHV,*dHV2,*dHE,*dHE2,*dMA,*dEncMsg;
    float *dY,*dYmF,*dV,*dYn,*dYe,*dHEc,*dHVC,*dHVC2,*dCat,*dYmE,*dYn2,*dYe2;
    int *dIdx,*dR,*dC,*dYt,*dTab;
    auto up=[&](float** d, const std::vector<float>& h){workspace.allocate(d,h.size()*4);
        cudaMemcpy(*d,h.data(),h.size()*4,cudaMemcpyHostToDevice);};
    auto upi=[&](int** d, const std::vector<int>& h){workspace.allocate(d,h.size()*4);
        cudaMemcpy(*d,h.data(),h.size()*4,cudaMemcpyHostToDevice);};
    up(&dA,atoms); up(&dCa,ca); up(&dMask,maskF); up(&dY,Y); up(&dYmF,Ym);
    upi(&dR,bb.R_idx); upi(&dC,bb.chainLabel); upi(&dYt,Yt);
    std::vector<int> tab(periodic, periodic + 3*119); upi(&dTab,tab);
    workspace.allocate(&dIdx,(size_t)L*K*4); workspace.allocate(&dD,(size_t)L*K*4);
    workspace.allocate(&dEf,(size_t)L*K*H*4); workspace.allocate(&dMA,(size_t)L*K*4);
    workspace.allocate(&dHV,(size_t)L*H*4); cudaMemset(dHV,0,(size_t)L*H*4);
    workspace.allocate(&dHV2,(size_t)L*H*4);
    workspace.allocate(&dHE,(size_t)L*K*H*4); workspace.allocate(&dHE2,(size_t)L*K*H*4);
    workspace.allocate(&dEncMsg,(size_t)L*K*H*4);
    workspace.allocate(&dV,(size_t)L*M*H*4); workspace.allocate(&dYn,(size_t)L*M*H*4);
    workspace.allocate(&dYe,(size_t)L*M*M*H*4); workspace.allocate(&dHEc,(size_t)L*M*H*4);
    workspace.allocate(&dHVC,(size_t)L*H*4); workspace.allocate(&dHVC2,(size_t)L*H*4);
    workspace.allocate(&dCat,(size_t)L*M*2*H*4); workspace.allocate(&dYn2,(size_t)L*M*H*4);
    workspace.allocate(&dYe2,(size_t)L*M*M*H*4);
    std::vector<float> ymE((size_t)L*M*M);
    for (int i=0;i<L;++i) for (int a=0;a<M;++a) for (int b2=0;b2<M;++b2)
        ymE[((size_t)i*M+a)*M+b2] = Ym[(size_t)i*M+a]*Ym[(size_t)i*M+b2];
    up(&dYmE,ymE);

    cudaEvent_t e0,e1; workspace.createEvent(&e0); workspace.createEvent(&e1);
    cudaDeviceSynchronize(); cudaEventRecord(e0);
    knnK<<<L,256,L*sizeof(float)>>>(dCa,dMask,L,K,dIdx,dD);
    edgeFeaturesK<<<L*K,128>>>(dA,dIdx,dR,dC,
        w.at("features.embeddings.linear.weight"), w.at("features.embeddings.linear.bias"),
        w.at("features.edge_embedding.weight"),
        w.at("features.norm_edges.weight"), w.at("features.norm_edges.bias"), L,K,dEf);
    linAnyK<<<L*K,128>>>(dEf,w.at("W_e.weight"),w.at("W_e.bias"),H,H,dHE);
    ligandNodeK<<<L*M,128>>>(dA,dY,dYt,dTab,
        w.at("features.type_linear.weight"), w.at("features.type_linear.bias"),
        w.at("features.node_project_down.weight"), w.at("features.node_project_down.bias"),
        w.at("features.norm_nodes.weight"), w.at("features.norm_nodes.bias"), L,M,dV);
    ligandYNodesK<<<L*M,128>>>(dYt,dTab,w.at("features.y_nodes.weight"),
        w.at("features.norm_y_nodes.weight"), w.at("features.norm_y_nodes.bias"), L,M,dYn);
    ligandYEdgesK<<<L*M*M,128>>>(dY,w.at("features.y_edges.weight"),
        w.at("features.norm_y_edges.weight"), w.at("features.norm_y_edges.bias"), L,M,dYe);
    linAnyK<<<L*M,128>>>(dV,w.at("W_v.weight"),w.at("W_v.bias"),H,H,dHEc);
    cudaMemcpy(idxOut.data(),dIdx,(size_t)L*K*4,cudaMemcpyDeviceToHost);
    std::vector<float> ma((size_t)L*K);
    for (int i=0;i<L;++i) for (int k=0;k<K;++k)
        ma[(size_t)i*K+k] = maskF[i]*maskF[idxOut[(size_t)i*K+k]];
    cudaMemcpy(dMA,ma.data(),ma.size()*4,cudaMemcpyHostToDevice);
    for (int l=0;l<ENC_LAYERS;++l) {
        std::string p = "encoder_layers." + std::to_string(l) + ".";
        EncWeights ew{w.at(p+"W1.weight"),w.at(p+"W1.bias"),w.at(p+"W2.weight"),w.at(p+"W2.bias"),
            w.at(p+"W3.weight"),w.at(p+"W3.bias"),
            w.at(p+"W11.weight"),w.at(p+"W11.bias"),w.at(p+"W12.weight"),w.at(p+"W12.bias"),
            w.at(p+"W13.weight"),w.at(p+"W13.bias"),
            w.at(p+"norm1.weight"),w.at(p+"norm1.bias"),w.at(p+"norm2.weight"),w.at(p+"norm2.bias"),
            w.at(p+"norm3.weight"),w.at(p+"norm3.bias"),
            w.at(p+"dense.W_in.weight"),w.at(p+"dense.W_in.bias"),
            w.at(p+"dense.W_out.weight"),w.at(p+"dense.W_out.bias")};
        encMsgK<<<L*K,128>>>(dHV,dHE,dIdx,dMA,ew,L,K,dEncMsg);
        encReduceK<<<L,128>>>(dEncMsg,dHV,dMask,ew,L,K,dHV2);
        cudaMemcpy(dHV,dHV2,(size_t)L*H*4,cudaMemcpyDeviceToDevice);
        encEdgeK<<<L*K,128>>>(dHV,dHE,dIdx,ew,L,K,dHE2);
        cudaMemcpy(dHE,dHE2,(size_t)L*K*H*4,cudaMemcpyDeviceToDevice);
    }
    linAnyK<<<L,128>>>(dHV,w.at("W_c.weight"),w.at("W_c.bias"),H,H,dHVC);
    linAnyK<<<L*M,128>>>(dYn,w.at("W_nodes_y.weight"),w.at("W_nodes_y.bias"),H,H,dYn2);
    linAnyK<<<L*M*M,128>>>(dYe,w.at("W_edges_y.weight"),w.at("W_edges_y.bias"),H,H,dYe2);
    size_t sh = (size_t)(HIDDEN*2 + HIDDEN*4 + FF_DIM)*4 + 4096;
    for (int i=0;i<2;++i) {
        msgLayerK<<<L*M,128,sh>>>(dYn2,dYe2,dYmE,dYmF,
            msgW(w,"y_context_encoder_layers."+std::to_string(i)+"."), L*M,M,H,dYn2);
        catTwoK<<<L*M,128>>>(dHEc,dYn2,H,H,dCat);
        msgLayerK<<<L,128,sh>>>(dHVC,dCat,dYmF,dMask,
            msgW(w,"context_encoder_layers."+std::to_string(i)+"."), L,M,2*H,dHVC2);
        cudaMemcpy(dHVC,dHVC2,(size_t)L*H*4,cudaMemcpyDeviceToDevice);
    }
    fuseContextK<<<L,128>>>(dHV,dHVC,w.at("V_C.weight"),
        w.at("V_C_norm.weight"), w.at("V_C_norm.bias"), L);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms=0; cudaEventElapsedTime(&ms,e0,e1);
    cudaMemcpy(hVOut.data(),dHV,(size_t)L*H*4,cudaMemcpyDeviceToHost);
    cudaMemcpy(hEOut.data(),dHE,(size_t)L*K*H*4,cudaMemcpyDeviceToHost);
    return ms;
}

int main(int argc, char** argv) {
    std::string orderFile, pdbPath, designChains = "A";
    std::string blob = "mpnn/weights/proteinmpnn.bin";
    bool serve = false;
    std::string omit, biasSpec, fixedSpec;
    std::string periodicFile = "mpnn/weights/periodic_table.bin";
    bool greedy = false, scored = false;
    int samples = 8, seed = 7;
    float temperature = .1f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--capabilities") { puts("sample-confidence"); return 0; }
        else if (a == "--weights") blob = next();
        else if (a == "--samples") samples = atoi(next().c_str());
        else if (a == "--temperature") temperature = atof(next().c_str());
        else if (a == "--seed") seed = atoi(next().c_str());
        else if (a == "--order") orderFile = next();
        else if (a == "--argmax") greedy = true;
        else if (a == "--scores") scored = true;
        else if (a == "--pdb") pdbPath = next();
        else if (a == "--chains-to-design") designChains = next();
        else if (a == "--serve") serve = true;
        else if (a == "--omit") omit = next();
        else if (a == "--periodic") periodicFile = next();
        else if (a == "--bias") biasSpec = next();
        else if (a == "--fixed") fixedSpec = next();
        else { fprintf(stderr, "cf-mpnn: unknown flag %s\n", a.c_str()); return 2; }
    }
    if (!serve && pdbPath.empty()) {
        fprintf(stderr, "cf-mpnn: --pdb <file> [--serve]\n"); return 2; }

    Weights w;
    if (!w.load(blob)) return 1;

    if (serve) {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        printf("ready\n"); fflush(stdout);
        char line[8192];
        while (fgets(line, sizeof line, stdin)) {
            char p[2048] = {0}, ch[64] = {0}, om[32] = {0}, wb[2048] = {0};
            char bs[256] = {0}, fx[4096] = {0};
            int ns = 8, sd = 7, scores = 0; float tp = .1f;
            if (sscanf(line, "%2047s %63s %d %d %f %31s %2047s %255s %4095s %d",
                       p, ch, &ns, &sd, &tp, om, wb, bs, fx, &scores) < 1)
                continue;

            if (wb[0] && blob != wb) {
                if (!w.load(wb)) { printf("error: cannot load MPNN checkpoint\n\n"); continue; }
                blob = wb;
            }
            int status = 1;
            try {
                status = runOnce(p, ch[0] ? ch : "A", w, ns, sd, tp, false, "", true,
                                 (om[0] && om[0] != '-') ? om : "", periodicFile,
                                 (bs[0] && bs[0] != '-') ? bs : "", (fx[0] && fx[0] != '-') ? fx : "", scores != 0);
            } catch (const std::exception& error) {
                fprintf(stderr, "cf-mpnn: %s\n", error.what());
            }
            if (status) puts("error: native MPNN request failed");
            printf("\n"); fflush(stdout);
        }
        return 0;
    }
    try {
        return runOnce(pdbPath, designChains, w, samples, seed, temperature, greedy,
                       orderFile, false, omit, periodicFile, biasSpec, fixedSpec, scored);
    } catch (const std::exception& error) {
        fprintf(stderr, "cf-mpnn: %s\n", error.what());
        return 1;
    }
}

static int runOnce(const std::string& pdbPath, const std::string& designChains,
                   const Weights& w, int samples, int seed, float temperature,
                   bool greedy, const std::string& orderFile, bool quiet,
                   const std::string& omit, const std::string& periodicFile,
                   const std::string& biasSpec, const std::string& fixedSpec, bool scored) {

    if (w.offset.count("features.node_embedding.weight")) {
        if (scored) { fprintf(stderr, "cf-mpnn: confidence is unavailable for NAMPNN\n"); return 2; }
        return runNaOnce(pdbPath, designChains, w, samples, seed, temperature,
                         greedy, orderFile, quiet);
    }
    RequestWorkspace workspace;

    int K = 48;
    const int B = samples, H = HIDDEN;
    int L = 0;

    std::vector<float> hVh, hEh;
    std::vector<int> idx, maskI, chainI, Strue0;
    Backbone bb;
    float encodeMs = 0.f; double readMs = 0; bool ligand = false;
    double tRead0 = (double)clock() / CLOCKS_PER_SEC;
    {
        if (!readBackbone(pdbPath, designChains, bb)) return 1;
        L = bb.L;

        ligand = w.offset.count("features.y_nodes.weight") > 0;
        if (ligand) K = 32;
        if (L < K) K = L;
        maskI = bb.mask; chainI = bb.chainMask;
        idx.assign((size_t)L * K, 0);
        hVh.assign((size_t)L * H, 0.f);
        hEh.assign((size_t)L * K * H, 0.f);
        readMs = ((double)clock() / CLOCKS_PER_SEC - tRead0) * 1000.0;
        if (ligand) {
            std::vector<int> tab(3*119, 0);
            FILE* tf = fopen(periodicFile.c_str(), "rb");
            if (!tf || fread(tab.data(), 4, tab.size(), tf) != tab.size()) {
                fprintf(stderr, "cf-mpnn: ligand model needs --periodic <table.bin>\n");
                return 2;
            }
            fclose(tf);
            encodeMs = runLigandEncode(bb, w, K, 25, tab.data(), idx, hVh, hEh);
        } else {
            encodeMs = runEncode(bb, w, K, idx, hVh, hEh);
        }
    }

    std::vector<int> Strue = bb.S;

    if (!fixedSpec.empty()) {
        std::vector<int> designable;
        for (int i = 0; i < L; ++i) if (chainI[i]) designable.push_back(i);
        size_t at = 0;
        while (at < fixedSpec.size()) {
            size_t comma = fixedSpec.find(',', at);
            std::string tok = fixedSpec.substr(at, comma == std::string::npos
                                               ? std::string::npos : comma - at);
            at = (comma == std::string::npos) ? fixedSpec.size() : comma + 1;
            if (tok.empty()) continue;
            int k = atoi(tok.c_str());
            if (k < 0 || k >= (int)designable.size()) {
                fprintf(stderr, "cf-mpnn: --fixed index %d outside the designed chain\n", k);
                return 2;
            }
            chainI[designable[k]] = 0;
        }
    }
    int mutableCount = 0;
    for (int i = 0; i < L; ++i) {
        chainI[i] *= maskI[i];
        mutableCount += chainI[i];
    }

    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<std::pair<float,int>> keyed(L);
    for (int i = 0; i < L; ++i)
        keyed[i] = {((float)chainI[i] * maskI[i] + 1e-4f) * fabsf(normal(rng)), i};
    std::sort(keyed.begin(), keyed.end());
    std::vector<int> order(L), rank(L);
    for (int i = 0; i < L; ++i) { order[i] = keyed[i].second; rank[order[i]] = i; }
    if (!orderFile.empty()) {
        if (!readDecodingOrder(orderFile, L, order)) return 2;
        for (int i = 0; i < L; ++i) rank[order[i]] = i;
    }

    std::vector<float> bw((size_t)B * L * K), fw((size_t)B * L * K);
    for (int t = 0; t < L; ++t)
        for (int k = 0; k < K; ++k) {
            int j = idx[(size_t)t * K + k];
            float before = (rank[j] < rank[t]) ? 1.f : 0.f;
            float m = (float)maskI[t];
            for (int b = 0; b < B; ++b) {
                bw[((size_t)b * L + t) * K + k] = m * before;
                fw[((size_t)b * L + t) * K + k] = m * (1.f - before);
            }
        }

    float *dHVenc, *dHE, *dHS, *dBw, *dFw;
    int *dIdx, *dS;
    workspace.allocate(&dHVenc, (size_t)L*H*4);  cudaMemcpy(dHVenc, hVh.data(), (size_t)L*H*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dHE, (size_t)L*K*H*4);   cudaMemcpy(dHE, hEh.data(), (size_t)L*K*H*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dIdx, idx.size()*4);     cudaMemcpy(dIdx, idx.data(), idx.size()*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dBw, bw.size()*4);       cudaMemcpy(dBw, bw.data(), bw.size()*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dFw, fw.size()*4);       cudaMemcpy(dFw, fw.data(), fw.size()*4, cudaMemcpyHostToDevice);
    workspace.allocate(&dHS, (size_t)B*L*H*4);   cudaMemset(dHS, 0, (size_t)B*L*H*4);
    workspace.allocate(&dS, (size_t)B*4);
    {
        std::vector<int> fixedS(B);
        for (int t = 0; t < L; ++t) {
            if (chainI[t]) continue;
            for (int b = 0; b < B; ++b) fixedS[b] = Strue[t];
            cudaMemcpy(dS, fixedS.data(), B*4, cudaMemcpyHostToDevice);
            for (int b = 0; b < B; ++b) writeHsK<<<1, 128>>>(dHS, w.at("W_s.weight"), dS, b, t, L);
        }
        cudaDeviceSynchronize();
    }

    std::vector<float*> stack(DEC_LAYERS + 1);
    for (int l = 0; l <= DEC_LAYERS; ++l) {
        workspace.allocate(&stack[l], (size_t)B*L*H*4);
        cudaMemset(stack[l], 0, (size_t)B*L*H*4);
    }
    for (int b = 0; b < B; ++b)
        cudaMemcpy(stack[0] + (size_t)b*L*H, dHVenc, (size_t)L*H*4, cudaMemcpyDeviceToDevice);

    DecWeights dw[DEC_LAYERS];
    for (int l = 0; l < DEC_LAYERS; ++l) {
        std::string p = "decoder_layers." + std::to_string(l) + ".";
        dw[l] = {w.at(p+"W1.weight"), w.at(p+"W1.bias"), w.at(p+"W2.weight"), w.at(p+"W2.bias"),
                 w.at(p+"W3.weight"), w.at(p+"W3.bias"),
                 w.at(p+"norm1.weight"), w.at(p+"norm1.bias"),
                 w.at(p+"norm2.weight"), w.at(p+"norm2.bias"),
                 w.at(p+"dense.W_in.weight"), w.at(p+"dense.W_in.bias"),
                 w.at(p+"dense.W_out.weight"), w.at(p+"dense.W_out.bias")};
    }

    std::vector<std::string> seqs(B, std::string(L, 'X'));
    std::uniform_real_distribution<float> uniform(0.f, 1.f);
    cudaEvent_t t0, t1; workspace.createEvent(&t0); workspace.createEvent(&t1);
    cudaDeviceSynchronize(); cudaEventRecord(t0);

    std::vector<float> uni((size_t)L * B);
    for (auto& u : uni) u = uniform(rng);
    float* dUni; workspace.allocate(&dUni, uni.size()*4);
    cudaMemcpy(dUni, uni.data(), uni.size()*4, cudaMemcpyHostToDevice);
    int* dChain; workspace.allocate(&dChain, L*4); cudaMemcpy(dChain, chainI.data(), L*4, cudaMemcpyHostToDevice);
    int* dStrue; workspace.allocate(&dStrue, L*4); cudaMemcpy(dStrue, Strue.data(), L*4, cudaMemcpyHostToDevice);
    int* dSall;  workspace.allocate(&dSall, (size_t)B*L*4);
    int omitHost[20] = {0};
    for (char c : omit) { const char* f = strchr(AA, c); if (f) omitHost[f - AA] = 1; }
    int* dOmit; workspace.allocate(&dOmit, 20*4);
    cudaMemcpy(dOmit, omitHost, 20*4, cudaMemcpyHostToDevice);
    float biasHost[20] = {0.f};
    for (size_t at = 0; at < biasSpec.size(); ) {
        size_t comma = biasSpec.find(',', at);
        std::string tok = biasSpec.substr(at, comma == std::string::npos
                                          ? std::string::npos : comma - at);
        at = (comma == std::string::npos) ? biasSpec.size() : comma + 1;
        size_t colon = tok.find(':');
        if (colon == std::string::npos || colon == 0) continue;
        const char* f = strchr(AA, tok[0]);
        if (!f) { fprintf(stderr, "cf-mpnn: --bias letter %c\n", tok[0]); return 2; }
        biasHost[f - AA] = (float)atof(tok.c_str() + colon + 1);
    }
    float* dBias; workspace.allocate(&dBias, 20*4);
    cudaMemcpy(dBias, biasHost, 20*4, cudaMemcpyHostToDevice);
    float* dMsg; workspace.allocate(&dMsg, (size_t)B*K*HIDDEN*4);
    float* dLogProb = nullptr;
    if (scored) {
        workspace.allocate(&dLogProb, (size_t)B * sizeof(float));
        cudaMemset(dLogProb, 0, (size_t)B * sizeof(float));
    }

    for (int step = 0; step < L; ++step) {
        int t = order[step];
        for (int l = 0; l < DEC_LAYERS; ++l) {
            decMsgK<<<B*K, 128>>>(stack[l], dHVenc, dHE, dHS, dIdx, dBw, dFw,
                                  dw[l], t, L, K, B, dMsg);
            decReduceK<<<B, 128>>>(dMsg, stack[l], dw[l], t, L, K, B, stack[l+1]);
        }
        sampleStepK<<<B, 128>>>(stack[DEC_LAYERS], w.at("W_out.weight"), w.at("W_out.bias"),
                                w.at("W_s.weight"), dChain, dStrue, dUni, greedy ? 1 : 0,
                                dOmit, dBias, temperature, t, L, B,
                                dSall + (size_t)step*B, dHS, dLogProb);
    }
    cudaDeviceSynchronize();
    {   std::vector<int> picks((size_t)L*B);
        cudaMemcpy(picks.data(), dSall, picks.size()*4, cudaMemcpyDeviceToHost);
        for (int step = 0; step < L; ++step) {
            int t = order[step];
            for (int b = 0; b < B; ++b) {
                int v = picks[(size_t)step*B + b];
                seqs[b][t] = v < 20 ? AA[v] : 'X';
            }
        }
    }
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "cf-mpnn: %s\n", cudaGetErrorString(err)); return 1; }
    if (scored) {
        std::vector<float> logProb(B);
        cudaMemcpy(logProb.data(), dLogProb, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost);
        for (int b = 0; b < B; ++b)
            printf("%s\t%.4f\n", seqs[b].c_str(), expf(logProb[b] / std::max(1, mutableCount)));
    } else {
        for (auto& s : seqs) printf("%s\n", s.c_str());
    }
    fprintf(stderr, "# read %.1f ms | encode %.1f ms | decode %d residues x %d samples %.1f ms "
            "(%.2f ms/residue) | total %.1f ms\n", readMs, encodeMs, L, B, ms, ms / L,
            readMs + encodeMs + ms);
    return 0;
}

static int runNaOnce(const std::string& pdbPath, const std::string& designChains,
                     const Weights& w, int samples, int seed, float temperature,
                     bool greedy, const std::string& orderFile, bool quiet) {
    RequestWorkspace workspace;
    const int H = HIDDEN, B = samples;
    NaBackbone bb;
    double tRead0 = (double)clock() / CLOCKS_PER_SEC;
    if (!readNaBackbone(pdbPath, designChains, bb)) return 1;
    const int L = bb.L;
    int K = L < 32 ? L : 32;
    double readMs = ((double)clock() / CLOCKS_PER_SEC - tRead0) * 1000.0;

    std::vector<float> prot(L), naM(L);
    for (int i = 0; i < L; ++i) {
        prot[i] = (bb.polymer[i] == 0) ? 1.f : 0.f;
        naM[i]  = (bb.polymer[i] == 1 || bb.polymer[i] == 2) ? 1.f : 0.f;
    }
    float *dX,*dXm,*dProt,*dNa,*dAug,*dAugM,*dCtr,*dD,*dE,*dV,*dMask,*dMA;
    float *dHV,*dHV2,*dHE,*dHE2,*dMsg;
    int *dIdx,*dR,*dC,*dPoly,*dChain,*dStrue;
    auto up=[&](float** d,const std::vector<float>& h){workspace.allocate(d,h.size()*4);
        cudaMemcpy(*d,h.data(),h.size()*4,cudaMemcpyHostToDevice);};
    auto upi=[&](int** d,const std::vector<int>& h){workspace.allocate(d,h.size()*4);
        cudaMemcpy(*d,h.data(),h.size()*4,cudaMemcpyHostToDevice);};
    up(&dX,bb.X); up(&dXm,bb.Xm); up(&dProt,prot); up(&dNa,naM); up(&dMask,bb.mask);
    upi(&dR,bb.R_idx); upi(&dC,bb.chainLabel); upi(&dPoly,bb.polymer);
    upi(&dChain,bb.chainMask); upi(&dStrue,bb.S);
    workspace.allocate(&dAug,(size_t)L*NA_AUG*3*4); workspace.allocate(&dAugM,(size_t)L*NA_AUG*4);
    workspace.allocate(&dCtr,(size_t)L*3*4); workspace.allocate(&dIdx,(size_t)L*K*4);
    workspace.allocate(&dD,(size_t)L*K*4); workspace.allocate(&dE,(size_t)L*K*H*4);
    workspace.allocate(&dV,(size_t)L*H*4); workspace.allocate(&dHV,(size_t)L*H*4);
    workspace.allocate(&dHV2,(size_t)L*H*4); workspace.allocate(&dHE,(size_t)L*K*H*4);
    workspace.allocate(&dHE2,(size_t)L*K*H*4); workspace.allocate(&dMA,(size_t)L*K*4);
    workspace.allocate(&dMsg,(size_t)L*K*H*4);

    cudaEvent_t e0,e1; workspace.createEvent(&e0); workspace.createEvent(&e1);
    cudaDeviceSynchronize(); cudaEventRecord(e0);
    naAugmentK<<<(L+127)/128,128>>>(dX,dXm,dProt,dNa,L,dAug,dAugM,dCtr);
    knnK<<<L,256,L*sizeof(float)>>>(dCtr,dMask,L,K,dIdx,dD);
    naEdgeK<<<L*K,256,(size_t)(NA_EDGE_IN+HIDDEN)*4>>>(dAug,dAugM,dIdx,dR,dC,
        w.at("features.embeddings.linear.weight"), w.at("features.embeddings.linear.bias"),
        w.at("features.edge_embedding.weight"),
        w.at("features.norm_edges.weight"), w.at("features.norm_edges.bias"), L,K,dE);
    naNodeK<<<L,128>>>(dPoly, w.at("features.node_embedding.weight"),
        w.at("features.norm_nodes.weight"), w.at("features.norm_nodes.bias"), L, dV);
    linAnyK<<<L,128>>>(dV,w.at("W_v.weight"),w.at("W_v.bias"),H,H,dHV);
    linAnyK<<<L*K,128>>>(dE,w.at("W_e.weight"),w.at("W_e.bias"),H,H,dHE);
    std::vector<int> idx((size_t)L*K);
    cudaMemcpy(idx.data(),dIdx,idx.size()*4,cudaMemcpyDeviceToHost);
    std::vector<float> ma((size_t)L*K);
    for (int i=0;i<L;++i) for (int k=0;k<K;++k)
        ma[(size_t)i*K+k] = bb.mask[i]*bb.mask[idx[(size_t)i*K+k]];
    cudaMemcpy(dMA,ma.data(),ma.size()*4,cudaMemcpyHostToDevice);
    for (int l=0;l<ENC_LAYERS;++l) {
        std::string p = "encoder_layers." + std::to_string(l) + ".";
        EncWeights ew{w.at(p+"W1.weight"),w.at(p+"W1.bias"),w.at(p+"W2.weight"),w.at(p+"W2.bias"),
            w.at(p+"W3.weight"),w.at(p+"W3.bias"),
            w.at(p+"W11.weight"),w.at(p+"W11.bias"),w.at(p+"W12.weight"),w.at(p+"W12.bias"),
            w.at(p+"W13.weight"),w.at(p+"W13.bias"),
            w.at(p+"norm1.weight"),w.at(p+"norm1.bias"),w.at(p+"norm2.weight"),w.at(p+"norm2.bias"),
            w.at(p+"norm3.weight"),w.at(p+"norm3.bias"),
            w.at(p+"dense.W_in.weight"),w.at(p+"dense.W_in.bias"),
            w.at(p+"dense.W_out.weight"),w.at(p+"dense.W_out.bias")};
        encMsgK<<<L*K,128>>>(dHV,dHE,dIdx,dMA,ew,L,K,dMsg);
        encReduceK<<<L,128>>>(dMsg,dHV,dMask,ew,L,K,dHV2);
        cudaMemcpy(dHV,dHV2,(size_t)L*H*4,cudaMemcpyDeviceToDevice);
        encEdgeK<<<L*K,128>>>(dHV,dHE,dIdx,ew,L,K,dHE2);
        cudaMemcpy(dHE,dHE2,(size_t)L*K*H*4,cudaMemcpyDeviceToDevice);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float encodeMs=0; cudaEventElapsedTime(&encodeMs,e0,e1);

    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<std::pair<float,int>> keyed(L);
    for (int i = 0; i < L; ++i)
        keyed[i] = {((float)bb.chainMask[i] * bb.mask[i] + 1e-4f) * fabsf(normal(rng)), i};
    std::sort(keyed.begin(), keyed.end());
    std::vector<int> order(L), rank(L);
    for (int i = 0; i < L; ++i) { order[i] = keyed[i].second; rank[order[i]] = i; }
    if (!orderFile.empty()) {
        if (!readDecodingOrder(orderFile, L, order)) return 2;
        for (int i = 0; i < L; ++i) rank[order[i]] = i;
    }
    std::vector<float> bw((size_t)B*L*K), fw((size_t)B*L*K);
    for (int t=0;t<L;++t) for (int k=0;k<K;++k) {
        int j = idx[(size_t)t*K+k];
        float before = (rank[j] < rank[t]) ? 1.f : 0.f, m = bb.mask[t];
        for (int b=0;b<B;++b) {
            bw[((size_t)b*L+t)*K+k] = m*before;
            fw[((size_t)b*L+t)*K+k] = m*(1.f-before);
        }
    }
    float *dBw,*dFw,*dHS,*dUni,*dMsgD; up(&dBw,bw); up(&dFw,fw);
    workspace.allocate(&dHS,(size_t)B*L*H*4); cudaMemset(dHS,0,(size_t)B*L*H*4);
    std::uniform_real_distribution<float> uniform(0.f, 1.f);
    std::vector<float> uni((size_t)L*B);
    for (auto& u : uni) u = uniform(rng);
    up(&dUni,uni);
    int* dSall; workspace.allocate(&dSall,(size_t)B*L*4);
    workspace.allocate(&dMsgD,(size_t)B*K*H*4);
    std::vector<float*> stack(DEC_LAYERS+1);
    for (int l=0;l<=DEC_LAYERS;++l) {
        workspace.allocate(&stack[l],(size_t)B*L*H*4); cudaMemset(stack[l],0,(size_t)B*L*H*4);
    }
    for (int b=0;b<B;++b)
        cudaMemcpy(stack[0]+(size_t)b*L*H,dHV,(size_t)L*H*4,cudaMemcpyDeviceToDevice);
    {
        std::vector<int> fixedS(B);
        int* dS1; workspace.allocate(&dS1,(size_t)B*4);
        for (int t=0;t<L;++t) {
            if (bb.chainMask[t]) continue;
            for (int b=0;b<B;++b) fixedS[b] = bb.S[t];
            cudaMemcpy(dS1,fixedS.data(),B*4,cudaMemcpyHostToDevice);
            for (int b=0;b<B;++b) writeHsK<<<1,128>>>(dHS,w.at("W_s.weight"),dS1,b,t,L);
        }
        cudaDeviceSynchronize();
    }
    DecWeights dw[DEC_LAYERS];
    for (int l=0;l<DEC_LAYERS;++l) {
        std::string p = "decoder_layers." + std::to_string(l) + ".";
        dw[l] = {w.at(p+"W1.weight"),w.at(p+"W1.bias"),w.at(p+"W2.weight"),w.at(p+"W2.bias"),
                 w.at(p+"W3.weight"),w.at(p+"W3.bias"),
                 w.at(p+"norm1.weight"),w.at(p+"norm1.bias"),
                 w.at(p+"norm2.weight"),w.at(p+"norm2.bias"),
                 w.at(p+"dense.W_in.weight"),w.at(p+"dense.W_in.bias"),
                 w.at(p+"dense.W_out.weight"),w.at(p+"dense.W_out.bias")};
    }
    cudaEvent_t t0,t1; workspace.createEvent(&t0); workspace.createEvent(&t1);
    cudaDeviceSynchronize(); cudaEventRecord(t0);
    for (int step=0; step<L; ++step) {
        int t = order[step];
        for (int l=0;l<DEC_LAYERS;++l) {
            decMsgK<<<B*K,128>>>(stack[l],dHV,dHE,dHS,dIdx,dBw,dFw,dw[l],t,L,K,B,dMsgD);
            decReduceK<<<B,128>>>(dMsgD,stack[l],dw[l],t,L,K,B,stack[l+1]);
        }
        naSampleStepK<<<B,128>>>(stack[DEC_LAYERS],w.at("W_out.weight"),w.at("W_out.bias"),
            w.at("W_s.weight"),dChain,dStrue,dPoly,dUni,greedy?1:0,temperature,t,L,B,
            dSall+(size_t)step*B,dHS);
    }
    cudaDeviceSynchronize();
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms=0; cudaEventElapsedTime(&ms,t0,t1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr,"cf-mpnn: %s\n",cudaGetErrorString(err)); return 1; }
    std::vector<int> picks((size_t)L*B);
    cudaMemcpy(picks.data(),dSall,picks.size()*4,cudaMemcpyDeviceToHost);
    std::vector<std::string> seqs(B, std::string(L,'X'));
    for (int step=0; step<L; ++step) {
        int t = order[step];
        for (int b=0;b<B;++b) {
            int v = picks[(size_t)step*B+b];
            seqs[b][t] = (v >= 0 && v < 33) ? AA33[v] : 'X';
        }
    }

    for (auto& s : seqs) {
        std::string out;
        for (int t = 0; t < L; ++t) {
            if (t && bb.chainLabel[t] != bb.chainLabel[t-1]) out += '/';
            out += s[t];
        }
        printf("%s\n", out.c_str());
    }
    fprintf(stderr, "# nampnn | read %.1f ms | encode %.1f ms | decode %d residues x %d samples "
            "%.1f ms (%.2f ms/residue) | total %.1f ms\n", readMs, encodeMs, L, B, ms, ms/L,
            readMs + encodeMs + ms);
    return 0;
}
