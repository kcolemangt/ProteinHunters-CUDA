

#include "../ef2/src/shim.cuh"
#include "../ef2/src/atoms.cuh"
#include "../ef2/src/trunk.cuh"
#include "../ef2/src/msa.cuh"
#include "../ef2/src/walks.inc"
#include "ef2trunk.cuh"
#include "design_loss.cuh"
#include "sequence_design.cuh"
#include "distance_restraints.cuh"
#include <fstream>
#include <chrono>
#include <unistd.h>
#include <cerrno>

namespace g = grad;

static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d; GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(g::real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static g::real* devReal(const float* host, size_t n) { return devReal(std::vector<double>(host, host + n)); }
static g::real* devRealDev(const float* dev, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost));
  return devReal(std::vector<double>(h.begin(), h.end()));
}
static int* devI(const std::vector<int>& h) {
  int* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * 4));
  GK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
  return d;
}

struct Loader {
  g::Params ps;
  std::string prefix = "f/";
  std::function<void(const std::string&, g::Param&, size_t)> fn() {
    return [this](const std::string& nm, g::Param& p, size_t len) {
      std::string key = prefix + nm;
      if (!nm.rfind("lm/", 0)) key = shimKey(nm);
      if (!M.has(key)) { fprintf(stderr, "%s: not in the weights\n", key.c_str()); exit(1); }
      if (M.at(key).length != len) { fprintf(stderr, "%s: %zu in the weights, %zu expected\n", key.c_str(), (size_t)M.at(key).length, len); exit(1); }
      if (g::WEIGHT_GRADS) g::allocParam(p, key, len); else g::allocParamFrozen(p, key, len);
      ps.add(p);
      std::vector<float> h(len); GK(cudaMemcpy(h.data(), W(key), len * 4, cudaMemcpyDeviceToHost));
      std::vector<g::real> r(h.begin(), h.end());
      GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
    };
  }
};

namespace ef2design {
constexpr int AA = 20, FIRST = 2;

__global__ void softInputK(const g::real* baseAatype, const g::real* baseProfile, const g::real* pseudo,
                           const unsigned char* mask, const g::real* composition, g::real* aatype, g::real* profile,
                           int T, int K, int mode, const g::real* sequenceProfile) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)T * K) return;
  int t = (int)(i / K), c = (int)(i % K), a = c - FIRST;
  g::real v = baseAatype[i];
  if (mask[t]) v = a >= 0 && a < AA ? pseudo[(size_t)t * AA + a] : g::real(0);
  aatype[i] = v;
  if (!profile) return;
  g::real p = baseProfile[i];
  if (mask[t] && mode)
    p = a < 0 || a >= AA || mode == 4 ? g::real(0)
      : mode == 2 ? composition[a] : (sequenceProfile ? sequenceProfile : pseudo)[(size_t)t * AA + a];
  profile[i] = p;
}
__global__ void softBackwardK(const g::real* daatype, const g::real* dprofile, const unsigned char* mask,
                              g::real* dpseudo, int T, int K, int mode, const g::real* dquery) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)T * AA) return;
  int t = (int)(i / AA), a = (int)(i % AA);

  dpseudo[i] = mask[t] ? daatype[(size_t)t * K + FIRST + a] +
                         ((mode == 1 || mode == 6) && dprofile ? dprofile[(size_t)t * K + FIRST + a] : g::real(0)) +
                         (dquery ? dquery[i] : g::real(0))
                       : g::real(0);
}
__global__ void compositionK(const g::real* pseudo, const unsigned char* mask, g::real* composition, int T) {
  int a = threadIdx.x; if (a >= AA) return;
  g::real sum = 0, count = 0;
  for (int t = 0; t < T; ++t) if (mask[t]) { sum += pseudo[(size_t)t * AA + a]; count += 1; }
  composition[a] = sum / (count + g::real(1e-8));
}
}

static bool readExact(void* p, size_t bytes) { char* q = (char*)p; while (bytes) { ssize_t k = read(0, q, bytes); if (k < 0 && errno == EINTR) continue; if (k <= 0) return false; q += k; bytes -= k; } return true; }
static void writeExact(int fd, const void* p, size_t bytes) { const char* q = (const char*)p; while (bytes) { ssize_t k = write(fd, q, bytes); if (k < 0 && errno == EINTR) continue; if (k <= 0) throw std::runtime_error("client closed"); q += k; bytes -= k; } }

int main(int argc, char** argv) {
  const int response = dup(1); if (response < 0 || dup2(2, 1) < 0) return 2;

  std::string bundle, esmBundle, input, output = "ef2-design-probe", designBinCenters, family = "esmfold2", linearWeights, restraintFile;
  int device = 0, msaMode = 1, profileMode = 0, passesFlag = 0;
  bool tf32 = false, bf16 = false, describe = false, useGraph = false, weightGrads = false;
  bool detachRecycleState = false;
  double lmDropout = 0;
  uint64_t dropSeed = 17;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--bundle=", 9)) bundle = argv[i] + 9;
    else if (!strncmp(argv[i], "--esm-bundle=", 13)) esmBundle = argv[i] + 13;
    else if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
    else if (!strncmp(argv[i], "--output=", 9)) output = argv[i] + 9;
    else if (!strncmp(argv[i], "--family=", 9)) family = argv[i] + 9;
    else if (!strncmp(argv[i], "--device=", 9)) device = std::stoi(argv[i] + 9);
    else if (!strncmp(argv[i], "--design-bin-centers=", 21)) designBinCenters = argv[i] + 21;
    else if (!strncmp(argv[i], "--design-restraints=", 20)) restraintFile = argv[i] + 20;
    else if (!strncmp(argv[i], "--design-linear-weights=", 24)) linearWeights = argv[i] + 24;
    else if (!strncmp(argv[i], "--recycles=", 11)) passesFlag = atoi(argv[i] + 11) + 1;
    else if (!strncmp(argv[i], "--lm-dropout=", 13)) lmDropout = atof(argv[i] + 13);
    else if (!strncmp(argv[i], "--dropout-seed=", 15)) dropSeed = strtoull(argv[i] + 15, nullptr, 10);
    else if (!strncmp(argv[i], "--design-msa=", 13)) {
      std::string mode = argv[i] + 13;
      if (mode == "detached") msaMode = 1;
      else if (mode == "query_only") msaMode = 3;
      else if (mode == "query_grad") msaMode = 4;
      else throw std::runtime_error("invalid ESMFold2 design alignment mode");
    }
    else if (!strncmp(argv[i], "--design-profile=", 17)) {
      std::string mode = argv[i] + 17;
      if (mode == "frozen") profileMode = 0; else if (mode == "position_grad") profileMode = 1;
      else if (mode == "mean") profileMode = 2; else if (mode == "position") profileMode = 3;
      else if (mode == "zero") profileMode = 4; else if (mode == "argmax") profileMode = 5; else if (mode == "argmax_grad") profileMode = 6; else throw std::runtime_error("invalid design profile mode");
    }
    else if (!strcmp(argv[i], "--detach-recycle-state")) detachRecycleState = true;
    else if (!strcmp(argv[i], "--describe")) describe = true;
    else if (!strcmp(argv[i], "--cuda-graph")) useGraph = true;
    else if (!strcmp(argv[i], "--tf32")) tf32 = true;
    else if (!strcmp(argv[i], "--bf16")) bf16 = true;
    else if (!strcmp(argv[i], "--weight-grads")) weightGrads = true;
    else if (!strcmp(argv[i], "--diagnose-no-templates") || !strcmp(argv[i], "--diagnose-no-template-stack"))
      throw std::runtime_error("ESMFold2 has no template embedder; the template diagnostics do not apply");
    else throw std::runtime_error(std::string("unknown flag ") + argv[i]);
  }
  if (bundle.empty() || esmBundle.empty() || input.empty())
    throw std::runtime_error("--bundle=<ESMFold2 bundle> --esm-bundle=<ESM-C bundle> --input=<ef2 features> required");
  GK(cudaSetDevice(device));
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  { void* ws; CK(cudaMalloc(&ws, 64 << 20)); CB(cublasSetWorkspace(H, ws, 64 << 20)); }
  g::STREAM = STREAM;
  g::init(); g::setTf32(tf32); g::BF16 = bf16; g::WEIGHT_GRADS = weightGrads;

  FAST = false; GEMM16 = false; ATOM_BF16 = false;
  CB(cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH));

  if (std::string blob = findBlob(bundle); blob.empty()) M.loadBundle(bundle, "f");
  else {
    std::string base = blob.substr(blob.rfind('/') + 1);
    base.resize(base.size() - 8);
    const std::vector<std::string>* walk = base == "esmfold2" ? &walk_esmfold2()
                                         : base == "esmfold2_fast" ? &walk_esmfold2_fast() : nullptr;
    if (!walk) throw std::runtime_error(bundle + ": no weight walk for " + base + " (esmfold2, esmfold2_fast)");
    M.loadBundle(bundle, "", [walk](const std::map<std::string, std::vector<long long>>&) { return *walk; });
  }
  M.loadBundle(esmBundle, "c", nullptr, findBlob(esmBundle).empty() ? "blocks/" : "esmc/blocks/");
  const int weightSegs = (int)M.segs.size();
  for (int s = 0; s < weightSegs; ++s) M.upload(s);
  M.load(input);

  const int T = (int)M.meta("meta/tokens");
  int A = (int)M.len("atom_mask");
  const size_t initialAtoms = A;
  const int K = (int)M.meta("meta/classes"), C = (int)M.meta("meta/pairChannels");
  const int Si = (int)M.meta("meta/singleInputs"), B = (int)dimOf("f/distogram/weights", 1);
  const int nBlocks = (int)M.meta("meta/blocks");
  const bool parcae = parcaeRecycle();
  const int nLm = parcae ? (int)M.meta("meta/lmEncoderBlocks") : 0;
  const int nCoda = parcae ? (int)M.meta("meta/codaBlocks") : 0;
  const int passes = passesFlag > 0 ? passesFlag : M.has("meta/loops") ? (int)M.meta("meta/loops") + 1 : 4;
  const bool msaFeatures = M.has("meta/msaFeatures") && M.meta("meta/msaFeatures") > 0;
  const bool withMsa = hasMsaEncoder();
  if (msaMode >= 3 && (!withMsa || weightGrads))
    throw std::runtime_error("fractional ESMFold2 query requires an MSA encoder and frozen weights");
  if (profileMode >= 5 && !msaFeatures)
    throw std::runtime_error("one-hot ESMFold2 profile requires profile features");
  const int msaDepth = withMsa ? (int)M.meta("meta/msa_depth") : 0;
  const int msaMax = withMsa ? (int)M.meta("meta/msaMaxDepth") : 0;
  const size_t PT = (size_t)T * T, P = PT * C;
  if (withMsa && msaDepth > msaMax)
    throw std::runtime_error("an alignment deeper than the encoder's maximum would be SUBSAMPLED at random; "
                             "prepare at most " + std::to_string(msaMax) + " rows");
  if (describe) {
    printf("recycle_state_gradient=%s\n", detachRecycleState ? "detached" : "full");
    printf("family=%s tokens=%d atoms=%d classes=%d pair=%d singleInputs=%d distogramBins=%d blocks=%d passes=%d "
           "parcae=%d lmEncoder=%d coda=%d msaEncoder=%d msaDepth=%d msaFeatures=%d halfBias=%d\n",
           family.c_str(), T, A, K, C, Si, B, nBlocks, passes, (int)parcae, nLm, nCoda, (int)withMsa, msaDepth,
           (int)msaFeatures, (int)(M.has("f/distogram/halfBias") && M.meta("f/distogram/halfBias") != 0));
    printf("soft-input kernel: aatype written directly (ef2 takes a continuous one-hot; no soft-input kernel needed)\n");
    fflush(stdout); return 0;
  }

  const bool blobTower = M.has("c/esmc/embed/weights");
  int blobLayers = 0;
  while (blobTower && M.has("c/esmc/blocks/qkv/" + std::to_string(blobLayers) + "/weights")) ++blobLayers;
  const bool residentTower = M.has("c/blocks/0/fc2/weightsT");
  const int layers = blobTower ? blobLayers : (int)M.meta("meta/layers");
  const int width = blobTower ? (int)dimOf("c/esmc/embed/weights", 1) : (int)M.meta("meta/width");
  Esmc tower{(int)M.meta("meta/lm_rows"), width, blobTower ? width / 64 : (int)M.meta("meta/heads"),
             residentTower ? (int)dimOf("c/blocks/0/fc2/weightsT", 1) : (int)dimOf(towerKey("blocks/0/fc2/weights"), 0),
             layers, C, (float)sqrt(layers / 36.0)};
  // Input features change during design; folding and language-model weights stay resident.
  g::real* lmZ = nullptr;
  auto updateLanguageModel = [&] {
    buildBonds(T);
    float* lmZf = dalloc(P);
    auto t0 = std::chrono::steady_clock::now();
    languageModel(tower, Idev("lm/ids"), Idev("lm/sequence_id"), Idev("lm/token_to_row"), T, lmZf, nullptr);
    CK(cudaStreamSynchronize(STREAM));
    fprintf(stderr, "language model (%d rows, %d layers of %d) %.1f ms\n", tower.rows, layers, width,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (lmZ) GK(cudaFree(lmZ));
    lmZ = devRealDev(lmZf, P);
    CK(cudaFree(lmZf));
    releaseScratch({ "tower.", "esmc.", "shim." });
  };
  updateLanguageModel();

  Loader L;
  g::ef2::InputsEmbedder ie;
  g::ef2::ZInit zm;
  g::ef2::Trunk tk;
  g::ef2::Distogram dg;
  g::ef2::MsaEncoder me;
  const int Ct = (int)dimOf("f/atom/toToken", 1);
  Atoms at = prepareAtoms(A, "atom");
  g::ef2::forEachParam(ie, ATOM_FEATURES, at.ctx.C, at.ctx.hidden, (int)M.meta("meta/atomBlocks"), Ct, K,
                       INPUTS_HALF_WINDOW, L.fn());
  g::ef2::forEachParam(zm, Si, C, L.fn());
  {
    const int pf = (int)(M.at("f/blocks/0/pairTransition/transition1").length / (2 * (size_t)C * C));
    g::ef2::forEachParam(tk, C, pf, nBlocks, nLm, nCoda, parcae, L.fn());
  }
  g::ef2::forEachParam(dg, C, B, L.fn());
  if (withMsa) {
    const int Cm = (int)M.meta("meta/msaChannels"), Hm = (int)M.meta("meta/msaHeads");
    const int D = (int)M.meta("meta/msaHeadWidth"), Hh = (int)M.meta("meta/opmHidden"), nb = (int)M.meta("meta/msaBlocks");
    const int pf = (int)(M.at("f/msaEncoder/blocks/0/pairTransition/transition1").length / (2 * (size_t)C * C));
    const int mf = (int)(M.at("f/msaEncoder/blocks/0/msaTransition/transition1").length / (2 * (size_t)Cm * Cm));
    g::ef2::forEachParam(me, Si, Cm, C, Hm, D, Hh, nb, pf, mf, L.fn(), [](const std::string& n) { return M.has("f/" + n); });
  }

  if (M.has("f/distogram/halfBias") && M.meta("f/distogram/halfBias") != 0) {
    std::vector<g::real> b(B); GK(cudaMemcpy(b.data(), dg.lin.b.w, B * sizeof(g::real), cudaMemcpyDeviceToHost));
    for (auto& v : b) v *= 2;
    GK(cudaMemcpy(dg.lin.b.w, b.data(), B * sizeof(g::real), cudaMemcpyHostToDevice));
  }

  g::ef2::InputsBatch ib{};
  g::ef2::Tokens tok{};
  g::ef2::MsaBatch mb{};
  g::real *baseAatype = nullptr, *baseProfile = nullptr;
  g::real* aatype; GK(cudaMalloc(&aatype, (size_t)T * K * sizeof(g::real)));
  g::real* profile = nullptr;
  if (msaFeatures) GK(cudaMalloc(&profile, (size_t)T * K * sizeof(g::real)));
  unsigned char *dm = nullptr, *dt = nullptr;
  auto bindInput = [&] {
    {
      std::vector<float> maskH(A), cosH((size_t)A * 16), sinH((size_t)A * 16);
      GK(cudaMemcpy(maskH.data(), at.ctx.mask, A * 4, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(cosH.data(), at.ctx.cosT, (size_t)A * 16 * 4, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(sinH.data(), at.ctx.sinT, (size_t)A * 16 * 4, cudaMemcpyDeviceToHost));
      ib.L = g::ef2::AtomLayout{A, at.ctx.nValid, at.ctx.valid, devReal(maskH.data(), A),
                                devReal(cosH.data(), (size_t)A * 16), devReal(sinH.data(), (size_t)A * 16)};
      float* featF = dalloc((size_t)A * ATOM_FEATURES);
      atomFeaturesK<<<blocks((size_t)A * ATOM_FEATURES), 256, 0, STREAM>>>(W("ref_pos"), W("ref_charge"), at.ctx.mask,
        Idev("ref_element"), Idev("ref_atom_name_chars"), featF, A);
      CK(cudaStreamSynchronize(STREAM));
      ib.feat = devRealDev(featF, (size_t)A * ATOM_FEATURES);
      CK(cudaFree(featF));
      ib.tokStart = at.ctx.tokenStart; ib.tokAtoms = at.ctx.tokenAtoms;
      ib.delMean = devReal(M.f("deletion_mean"), T);
      ib.T = T;
    }
    baseAatype = devReal(M.f("aatype"), (size_t)T * K);
    baseProfile = msaFeatures ? devReal(M.f("profile"), (size_t)T * K) : nullptr;
    ib.aatype = aatype; ib.profile = profile;

    tok = g::ef2::Tokens{Idev("residue_index"), Idev("asym_id"), Idev("sym_id"), Idev("entity_id"), Idev("token_index"),
                       devReal(M.f("token_bonds"), PT), T};
    mb = g::ef2::MsaBatch{nullptr, nullptr, nullptr, 0, T};
    if (withMsa) {
      const int S = msaDepth;
      const int* rowsH = M.i("msa/rows"); const float* delH = M.f("msa/deletion");
      mb = g::ef2::MsaBatch{devI(std::vector<int>(rowsH, rowsH + (size_t)S * T)),
                            devReal(delH, (size_t)S * T),
                            devReal(std::vector<double>((size_t)S * T, 1)), S, T};
    }

    auto maskNamed = [&](const char* a, const char* b) {
      const std::string n = M.has(a) ? a : b;
      if (!M.has(n)) throw std::runtime_error(std::string("the input carries no ") + a + "; prepare design masks first");
      if (M.len(n) != (size_t)T) throw std::runtime_error(n + " is not one value a token");
      std::vector<unsigned char> h(T);
      const int* v = M.i(n);
      for (int i = 0; i < T; ++i) h[i] = v[i] != 0;
      unsigned char* d; GK(cudaMalloc(&d, T)); GK(cudaMemcpy(d, h.data(), T, cudaMemcpyHostToDevice));
      return d;
    };
    dm = maskNamed("design_mask", "batch.designMask");
    dt = maskNamed("target_mask", "batch.targetMask");
  };
  auto releaseInput = [&] {
    GK(cudaStreamSynchronize(STREAM));
    for (const void* p : {(const void*)ib.L.mask, (const void*)ib.L.cosT, (const void*)ib.L.sinT,
                          (const void*)ib.feat, (const void*)ib.delMean, (const void*)baseAatype,
                          (const void*)baseProfile, (const void*)tok.bonds, (const void*)mb.rows,
                          (const void*)mb.del, (const void*)mb.mask, (const void*)dm, (const void*)dt})
      if (p) GK(cudaFree((void*)p));
    freeAtoms(at);
  };
  bindInput();

  std::map<std::string, Entry> inputLayout;
  for (const auto& [name, e] : M.index) if (e.seg == weightSegs) inputLayout[name] = e;
  auto compatibleInput = [&](const std::string& path) {
    Model candidate;
    candidate.load(path);
    bool compatible = candidate.index.size() == inputLayout.size();
    const std::set<std::string> atomFields = {"atom_mask", "ref_charge", "ref_element", "ref_space_uid",
                                              "ref_pos", "atom_to_token", "ref_atom_name_chars"};
    const size_t nextAtoms = candidate.has("atom_mask") ? candidate.len("atom_mask") : 0;
    if (!nextAtoms || nextAtoms > (1u << 28)) compatible = false;
    for (const auto& [name, e] : inputLayout) {
      auto it = candidate.index.find(name);
      if (it == candidate.index.end() || it->second.kind != e.kind) {
        compatible = false;
        continue;
      }
      if (name == "meta/atoms") {
        if (it->second.value != (double)nextAtoms) compatible = false;
      } else if (atomFields.count(name)) {
        if (e.length % initialAtoms || it->second.length != (e.length / initialAtoms) * nextAtoms)
          compatible = false;
      } else if (e.kind == 'm' ? it->second.value != e.value : it->second.length != e.length)
        compatible = false;
    }
    candidate.unload(0);
    return compatible;
  };

  if (designBinCenters.empty())
    throw std::runtime_error("ESMFold2's design objective requires explicit bin centres (--design-bin-centers=)");
  std::vector<double> mid(B);
  {
    std::ifstream f(designBinCenters);
    if (!f) throw std::runtime_error("Cannot open design bin centers: " + designBinCenters);
    double x;
    for (int i = 0; i < B; ++i)
      if (!(f >> x) || !std::isfinite(x) || (i && x <= mid[i - 1])) throw std::runtime_error("Invalid design bin centers");
      else mid[i] = x;
    if (f >> x) throw std::runtime_error("Too many design bin centers");
  }
  g::real* mids = devReal(mid);
  if (!linearWeights.empty()) throw std::runtime_error("the linear reference scalar is not wired for ESMFold2");

  auto alloc = [&](size_t n) { return devReal(std::vector<double>(n, 0)); };
  g::real* pseudo = alloc((size_t)T * 20);
  g::real* dpseudo = alloc((size_t)T * 20);
  g::real* composition = alloc(20);
  g::real* topResidueProfile = profileMode >= 5 ? alloc((size_t)T * 20) : nullptr;
  g::real* dquery = msaMode == 4 ? alloc((size_t)T * 20) : nullptr;
  g::real* sIn; GK(cudaMalloc(&sIn, (size_t)T * Si * sizeof(g::real)));
  g::real* zi; GK(cudaMalloc(&zi, P * sizeof(g::real)));
  g::real* z; GK(cudaMalloc(&z, P * sizeof(g::real)));
  g::real* logits; GK(cudaMalloc(&logits, PT * B * sizeof(g::real)));
  g::real* maps = alloc(3 * PT), *coef = alloc(3 * PT), *rows = alloc(T), *dlog = alloc(PT * B);
  g::real* daatype = alloc((size_t)T * K);
  g::real* dprofile = msaFeatures ? alloc((size_t)T * K) : nullptr;

  g::ef2::InputsSave is{};
  g::ef2::TrunkRun tr;
  g::ef2::MsaEncRun mrun;
  float wi = 1, wa = .5, wh = -.15, ci = 21, ca = 14; int ki = 2, ka = 4; bool perPos = true;

  g::design::DistanceRestraints restraints;
  restraints.load(restraintFile, T, mid);
  auto forward = [&] {
    g::ARENA.reset();
    if (profileMode == 2) ef2design::compositionK<<<1, 32, 0, STREAM>>>(pseudo, dm, composition, T);
    if (topResidueProfile)
      g::design::topResidueProfileK<<<g::blocks(T), 256, 0, STREAM>>>(pseudo, dm, topResidueProfile, T);
    if (msaMode >= 3) {
      mb.softQuery = pseudo;
      mb.designMask = dm;
    }
    ef2design::softInputK<<<g::blocks((size_t)T * K), 256, 0, STREAM>>>(baseAatype, baseProfile, pseudo, dm,
                                                                       composition, aatype, profile, T, K, profileMode, topResidueProfile);
    is = g::ef2::inputsForward(ie, ib, sIn);
    g::ef2::zinitForward(zm, tok, sIn, parcae ? nullptr : lmZ, zi);
    if (withMsa) g::ef2::msaEncForward(me, mb, mrun, sIn, zi);
    g::ef2::trunkForward(tk, tr, zi, parcae ? lmZ : nullptr, nullptr, T, passes, (g::real)lmDropout, dropSeed, z);
    g::ef2::distogramForward(dg, z, T, logits);
    g::design::contactMapsK<<<g::blocks(PT), 256, 0, STREAM>>>(logits, mids, maps, T, B, ci, ca);
    g::design::selectContactsK<<<g::blocks((size_t)T), 256, 0, STREAM>>>(maps, dm, dt, coef, rows, T, perPos, wi, wa, wh, ki, ka);
    restraints.forward(logits, mids, T, B);
  };
  auto backward = [&] {
    if (g::WEIGHT_GRADS) L.ps.zeroGrad();
    g::design::contactBackwardK<<<g::blocks(PT), 256, 0, STREAM>>>(logits, mids, maps, coef, dlog, T, B, ci, ca);
    restraints.backward(logits, mids, dlog, T, B);
    g::real* dz = g::ARENA.zeros(P);
    g::ef2::distogramBackward(dg, z, T, dlog, dz);
    g::real* dzi = g::ARENA.zeros(P);
    g::ef2::trunkBackward(tk, tr, zi, parcae ? lmZ : nullptr, dz, dzi, nullptr, nullptr, detachRecycleState);
    g::real* dsIn = g::ARENA.zeros((size_t)T * Si);

    if (withMsa) g::ef2::msaEncBackward(me, mb, mrun, sIn, dzi, dsIn, dquery);
    g::ef2::zinitBackward(zm, tok, sIn, dzi, dsIn, nullptr);
    GK(cudaMemsetAsync(daatype, 0, (size_t)T * K * sizeof(g::real), STREAM));
    if (dprofile) GK(cudaMemsetAsync(dprofile, 0, (size_t)T * K * sizeof(g::real), STREAM));
    g::ef2::inputsBackward(ie, ib, is, dsIn, daatype, dprofile);
    ef2design::softBackwardK<<<g::blocks((size_t)T * 20), 256, 0, STREAM>>>(daatype, dprofile, dm, dpseudo, T, K, profileMode, dquery);
  };

  fprintf(stderr, "ESMFold2 design worker: %d tokens, %d atoms, pair %d, %d blocks x %d passes%s%s, %d bins\n",
          T, A, C, nBlocks, passes, parcae ? ", parcae recycle" : "", withMsa ? ", MSA encoder" : "", B);
  uint32_t hello[6] = {0x50484355, 6, (uint32_t)T, (uint32_t)msaMode, (uint32_t)profileMode,
                       (uint32_t)std::max(msaDepth, 1)};
  writeExact(response, hello, sizeof(hello));
  std::vector<float> requestSequence((size_t)T * 20), gradient((size_t)T * 20), rowValues(T);
  cudaGraphExec_t executable = nullptr;
  std::vector<float> capturedCoefficients; std::vector<int32_t> capturedCounts; uint32_t capturedCommand = 0;
  while (true) {
    uint32_t command; if (!readExact(&command, 4) || command == 0) break;
    if (command == 3) {
      uint32_t length;
      if (!readExact(&length, 4) || length == 0 || length > (1u << 20))
        throw std::runtime_error("invalid feature path length");
      std::string path(length, '\0');
      if (!readExact(path.data(), length) || path.find('\0') != std::string::npos)
        throw std::runtime_error("invalid feature path");
      uint32_t updated = compatibleInput(path) ? 1 : 0;
      if (updated) {
        if (executable) { GK(cudaGraphExecDestroy(executable)); executable = nullptr; }
        releaseInput();
        forgetEntries(M.unload(weightSegs));
        M.segs.pop_back();
        M.load(path);
        A = (int)M.len("atom_mask");
        updateLanguageModel();
        at = prepareAtoms(A, "atom");
        bindInput();
      }
      writeExact(response, &updated, 4);
      continue;
    }
    if (command != 1 && command != 2) throw std::runtime_error("unknown command");
    float coefficients[5]; int32_t counts[3];
    if (!readExact(coefficients, sizeof(coefficients)) || !readExact(counts, sizeof(counts)) ||
        !readExact(requestSequence.data(), requestSequence.size() * 4)) throw std::runtime_error("incomplete request");
    for (float x : coefficients) if (!std::isfinite(x)) throw std::runtime_error("nonfinite coefficient");
    for (float x : requestSequence) if (!std::isfinite(x)) throw std::runtime_error("nonfinite sequence");
    wi = coefficients[0]; wa = coefficients[1]; wh = coefficients[2]; ci = coefficients[3]; ca = coefficients[4];
    ki = counts[0]; ka = counts[1]; perPos = counts[2];
    if (ki < 1 || ka < 1 || ci <= 1.5 || ca <= 1.5 || ci > 27 || ca > 27) throw std::runtime_error("unsupported contact settings");
    {
      std::vector<g::real> r(requestSequence.begin(), requestSequence.end());
      GK(cudaMemcpyAsync(pseudo, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice, STREAM));
      GK(cudaStreamSynchronize(STREAM));
    }
    const std::vector<float> currentCoefficients(coefficients, coefficients + 5);
    const std::vector<int32_t> currentCounts(counts, counts + 3);
    if (useGraph) {
      if (!executable || capturedCommand != command || capturedCoefficients != currentCoefficients || capturedCounts != currentCounts) {
        if (executable) { GK(cudaGraphExecDestroy(executable)); executable = nullptr; }
        forward(); if (command == 1) backward(); GK(cudaStreamSynchronize(STREAM));
        GK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
        forward(); if (command == 1) backward();
        cudaGraph_t graph; GK(cudaStreamEndCapture(STREAM, &graph));
        GK(cudaGraphInstantiate(&executable, graph, 0)); GK(cudaGraphDestroy(graph));
        capturedCommand = command; capturedCoefficients = currentCoefficients; capturedCounts = currentCounts;
      }
      GK(cudaGraphLaunch(executable, STREAM));
    } else { forward(); if (command == 1) backward(); }
    GK(cudaGetLastError()); GK(cudaStreamSynchronize(STREAM));
    {
      std::vector<g::real> r(T);
      GK(cudaMemcpy(r.data(), rows, T * sizeof(g::real), cudaMemcpyDeviceToHost));
      double sum = 0; for (g::real v : r) sum += (double)v;
      float loss = (float)(sum + restraints.loss());
      if (!std::isfinite(loss)) throw std::runtime_error("nonfinite loss");
      writeExact(response, &loss, 4);
    }
    if (command == 1) {
      std::vector<g::real> r((size_t)T * 20);
      GK(cudaMemcpy(r.data(), dpseudo, r.size() * sizeof(g::real), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < r.size(); ++i) gradient[i] = (float)r[i];
      writeExact(response, gradient.data(), gradient.size() * 4);
    }
  }
  if (executable) GK(cudaGraphExecDestroy(executable));
  close(response); return 0;
}
