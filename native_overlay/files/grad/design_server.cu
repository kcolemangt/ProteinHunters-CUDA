#define PROTEINHUNTERS_ESM2_REFERENCE_MATH


#include "../af3/src/trunk.cuh"
#include "../af3/src/diffusion.cuh"
#include "../cpp/featurise/af3_weights.h"
#include "af3embed.cuh"
#include "af3tmpl.cuh"

#include "sequence_design.cuh"
#include "design_loss.cuh"
#include "distance_restraints.cuh"
#include <fstream>
#include <chrono>
#include <unistd.h>
#include <cerrno>

namespace g = grad;

struct StageProfile {
  struct Entry { const char* name; cudaEvent_t start, end; };
  bool enabled=false; size_t next=0; std::vector<Entry> entries;
  int begin(const char* name) {
    if(!enabled)return -1;
    if(next==entries.size()){Entry e;GK(cudaEventCreate(&e.start));GK(cudaEventCreate(&e.end));entries.push_back(e);}
    auto& e=entries[next];e.name=name;GK(cudaEventRecord(e.start,STREAM));return (int)next++;
  }
  void end(int i){if(i>=0)GK(cudaEventRecord(entries[i].end,STREAM));}
  void reset(){next=0;}
  void report(){
    if(!enabled)return;
    std::map<std::string,double> sums;
    for(size_t i=0;i<next;++i){float ms;GK(cudaEventElapsedTime(&ms,entries[i].start,entries[i].end));sums[entries[i].name]+=ms;}
    fprintf(stderr,"STAGE_PROFILE");for(const auto& v:sums)fprintf(stderr," %s=%.6f",v.first.c_str(),v.second/1000.);fprintf(stderr,"\n");
  }
};
struct StageTimer { StageProfile& p; int i; StageTimer(StageProfile& p,const char* n):p(p),i(p.begin(n)){} ~StageTimer(){p.end(i);} };

static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d; GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(g::real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static g::real* devReal(const float* dev, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost));
  return devReal(std::vector<double>(h.begin(), h.end()));
}
static std::vector<float> hostF(const float* d, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h;
}
static std::vector<double> gauss(size_t n, unsigned seed, double sd) {
  std::vector<double> v(n);
  unsigned long long x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    double u1, u2;
    x = x * 6364136223846793005ull + 1442695040888963407ull; u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull; u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = sd * std::sqrt(-2 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  return v;
}
static g::af3::Gather gatherG(const ::Gather& q) { return g::af3::Gather{q.idx, devReal(q.mask, q.count), q.count}; }

static bool readExact(void* p,size_t bytes){char* q=(char*)p;while(bytes){ssize_t k=read(0,q,bytes);if(k<0&&errno==EINTR)continue;if(k<=0)return false;q+=k;bytes-=k;}return true;}
static void writeExact(int fd,const void* p,size_t bytes){const char* q=(const char*)p;while(bytes){ssize_t k=write(fd,q,bytes);if(k<0&&errno==EINTR)continue;if(k<=0)throw std::runtime_error("client closed");q+=k;bytes-=k;}}
int main(int argc, char** argv) {
  const int response=dup(1); if(response<0||dup2(2,1)<0)return 2;

  size_t activationCacheMb=0; bool autoActivationCache=false; bool profileStages=false;
  std::string designBinCenters;
  int msaMode=1, profileMode=0, vocabOffset=0, vocabSize=20;
  int failed = 0; std::string output="design-probe"; bool tf32=false, bf16=false, weightGrads=false; int device=0; bool useGraph=false, describe=false, skipTemplates=false; int recycles=0;
  bool detachRecycleState = false;
  std::string linearWeights, restraintFile;
  std::string bundle = "model-af3-full-f32", family = "af3", input = "grad/data/af3-in-af3", esmBundle = "af3am-esm2";
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--output=", 9)) output=argv[i]+9;
    if (!strncmp(argv[i], "--device=", 9)) device=std::stoi(argv[i]+9);
    constexpr char binOption[]="--design-bin-centers=";
    if (!strncmp(argv[i], binOption, sizeof(binOption)-1)) designBinCenters=argv[i]+sizeof(binOption)-1;
    if (!strcmp(argv[i], "--detach-recycle-state")) detachRecycleState = true;
    if (!strcmp(argv[i], "--cuda-graph")) useGraph=true;
    if (!strncmp(argv[i], "--activation-cache-mb=", 22)) {
      if (!strcmp(argv[i] + 22, "auto")) autoActivationCache = true;
      else activationCacheMb = std::stoull(argv[i] + 22);
    }
    if (!strcmp(argv[i], "--profile-stages")) profileStages=true;
    if (!strcmp(argv[i], "--describe")) describe=true;
    if (!strcmp(argv[i], "--diagnose-no-templates")) skipTemplates=true;
    if (!strcmp(argv[i], "--diagnose-no-template-stack")) g::af3::DIAGNOSE_NO_TEMPLATE_STACK=true;
    if (!strncmp(argv[i], "--design-restraints=", 20)) restraintFile=argv[i]+20;
    if (!strncmp(argv[i], "--design-linear-weights=", 24)) linearWeights=argv[i]+24;
    if (!strncmp(argv[i], "--design-msa=", 13)) {
      std::string mode=argv[i]+13;
      if(mode=="legacy")msaMode=0;else if(mode=="detached")msaMode=1;
      else if(mode=="boltzdesign")msaMode=2;else if(mode=="query_only")msaMode=3;
      else if(mode=="query_grad")msaMode=4;else throw std::runtime_error("invalid design MSA mode");
    }
    if (!strncmp(argv[i], "--design-profile=", 17)) {
      std::string mode=argv[i]+17;
      if(mode=="frozen")profileMode=0;else if(mode=="position_grad")profileMode=1;
      else if(mode=="mean")profileMode=2;else if(mode=="position")profileMode=3;
      else if(mode=="zero")profileMode=4;else if(mode=="argmax")profileMode=5;else if(mode=="argmax_grad")profileMode=6;else throw std::runtime_error("invalid design profile mode");
    }
    if (!strncmp(argv[i], "--recycles=", 11)) recycles=atoi(argv[i]+11);
    if (!strncmp(argv[i], "--vocab-offset=", 15)) vocabOffset=atoi(argv[i]+15);
    if (!strncmp(argv[i], "--vocab-size=", 13)) vocabSize=atoi(argv[i]+13);
    if (!strcmp(argv[i], "--tf32")) tf32=true;
    if (!strcmp(argv[i], "--bf16")) bf16=true;
    if (!strcmp(argv[i], "--weight-grads")) weightGrads=true;
    if (!strncmp(argv[i], "--esm-bundle=", 13)) esmBundle = argv[i] + 13;
    if (!strncmp(argv[i], "--bundle=", 9)) bundle = argv[i] + 9;
    else if (!strncmp(argv[i], "--family=", 9)) family = argv[i] + 9;
    else if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
  }
  if(recycles < 0)throw std::runtime_error("Recycles must be nonnegative");
  if(activationCacheMb && (recycles || weightGrads))throw std::runtime_error("Activation reuse requires zero recycles and frozen weights");
  if(autoActivationCache && (recycles || weightGrads)) autoActivationCache = false;
  if(activationCacheMb>SIZE_MAX/((size_t)1<<20))throw std::runtime_error("Activation cache budget is too large");
  const bool useActivationCache = activationCacheMb > 0 || autoActivationCache;
  if(profileStages)useGraph=false;
  GK(cudaSetDevice(device));
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
  g::init(); g::setTf32(tf32); g::BF16=bf16; g::WEIGHT_GRADS=weightGrads;g::af3::COMPACT_DESIGN_ACTIVATIONS=!weightGrads;
  if(useActivationCache)g::ARENA.growable();
  const std::string dialectFamily =
      (family == "openfold3") ? "openbind0" : (family == "protenix1") ? "protenix2" : family;
  M.loadBundle(bundle, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    lf::weights::Shapes S; S.shape = shapes; return lf::weights::af3WeightLines(dialectFamily, S); });
  M.load(input);
  const bool chai = M.flag("trunk.dialect.chaiTokenEmbedding");
  if (chai) {
    const int seg = (int)M.segs.size();
    M.loadBundle(esmBundle, "e", nullptr, "esm2/blocks/");
    M.upload(seg);
  }
  setAdaMode(M.flag("trunk.dialect.chaiAtomStack"));
  AtomShape sh = atomShape();
  const int n = sh.tokens; const size_t nn = (size_t)n * n, atoms = (size_t)n * sh.dense;
  auto has = [&](const std::string& k) { return M.has(k); };

  const std::string E = "targetFeat.encoder";
  g::af3::TargetFeat tfm;
  g::af3::DiffEncoder& e = tfm.enc;
  e.C = (int)M.meta(E + ".channels"); e.Cp = (int)M.meta(E + ".pairChannels"); e.H = (int)M.meta(E + ".heads");
  e.D = (int)M.meta(E + ".dimension"); e.perToken = (int)M.meta(E + ".perTokenChannels");

  e.Cst = has(E + ".embedTrunkSingleCond") ? (int)(M.at(E + ".embedTrunkSingleCond").length / e.C) : 0;
  e.Cz = has(E + ".embedTrunkPairCond") ? (int)(M.at(E + ".embedTrunkPairCond").length / e.Cp) : 0;
  e.chai = M.flag("trunk.dialect.chaiAtomStack");
  e.rawCharge = M.flag("trunk.dialect.rawRefCharge"); e.preTrunkQuery = M.flag("trunk.dialect.preTrunkQuery");
  e.keysUidFromQueries = M.flag("trunk.dialect.keysUidFromQueriesLayout"); e.maskPaddedKeys = M.flag("trunk.dialect.maskPaddedKeys");
  int nbE = 0; while (M.has(E + ".blocks." + std::to_string(nbE) + ".qProjection")) ++nbE;
  const bool perBlock = M.flag(E + ".pairNormPerBlock"), up = M.has(E + ".blocks.0.ffwAToB"),
             kq = M.has(E + ".blocks.0.queryLayerNormScale"), noTr2 = !M.has(E + ".blocks.0.Transition2");
  g::Params ps;
  auto load = [&](const std::string& nm, g::Param& p, size_t len) {
    if (g::WEIGHT_GRADS) g::allocParam(p, nm, len); else g::allocParamFrozen(p, nm, len);
    ps.add(p);
    if (M.at(nm).length != len) { fprintf(stderr, "%s: %zu in the bundle, %zu expected\n", nm.c_str(), M.at(nm).length, len); exit(1); }
    std::vector<float> h(len); GK(cudaMemcpy(h.data(), W(nm), len * 4, cudaMemcpyDeviceToHost));
    std::vector<g::real> r(h.begin(), h.end());
    GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
  };
  g::af3::forEachParam(e, E, "targetFeat.reference", nbE, perBlock, up, kq, noTr2, has, load);
  tfm.chai = chai;
  if (chai) {
    const std::string S = E + ".chaiToken.";
    const int Ct = (int)M.at(S + "tokenFeatureBias").length, P = e.perToken;
    g::af3::forEachParam(tfm.ct, P, Ct, (int)(M.at(S + "esmWeights").length / Ct), (int)(M.at(S + "singleProjInTrunk").length / (P + Ct)),
                         (int)(M.at(S + "singleProjInStructure").length / (P + Ct)), has(S + "dx"), load);
    tfm.flags.isDna = M.has("batch.isDna") ? Idev("batch.isDna") : nullptr;
  }
  tfm.atomOnly = M.flag("trunk.dialect.targetFeatAtomOnly");
  // Protenix-2, Mol-1 and OpenDDE: the stock 449-wide target_feat (two trailing DNA-unknown columns)
  tfm.dnClass = !tfm.atomOnly && !chai && M.flag("trunk.dialect.targetDnClass");
  if (tfm.dnClass) tfm.flags.isDna = M.has("batch.isDna") ? Idev("batch.isDna") : nullptr;
  if (tfm.atomOnly) {
    const std::string S = E + ".targetFeatSum.";
    g::af3::forEachParam(tfm.sum, e.perToken, (int)(M.at(S + "method").length / e.perToken), has(S + "dnResType"), load);
    auto flag = [&](const char* k) { return M.has(k) ? Idev(k) : nullptr; };
    tfm.flags = g::af3::TokenFlags{flag("batch.isDna"), flag("batch.isRna"), flag("batch.isLigand"), flag("batch.isModified")};
  }
  for (auto& b : e.stack.blocks) {
    const std::string B0 = E + ".blocks.0";
    b.keyMasked = M.flag(B0 + ".keyMaskedAtomAttention"); b.chained = M.flag(B0 + ".chainedAtomLayerNorm");
    b.noResidual = M.flag(B0 + ".diffusionNoResidual"); b.maskActPerBlock = M.flag(B0 + ".maskAtomActPerBlock");
  }

  const std::string TE = "trunk.embedder.";
  g::af3::TrunkEmbedder te;
  te.C = (int)M.meta(TE + "pairChannels"); te.Cs = (int)M.meta(TE + "singleChannels"); te.Cm = (int)M.meta(TE + "msaChannels");
  te.F = (int)M.meta(TE + "targetFeatWidth"); te.fromSingle = M.flag("trunk.dialect.pairInitFromSingle");
  te.msaWidth = (int)(M.at(TE + "msaActivations").length / te.Cm);
  te.pairedQuery = M.flag("trunk.dialect.msaPairedQueryRow");
  te.chai = M.flag("trunk.dialect.recycleFromInit");
  g::af3::forEachParam(te, has, load);
  g::af3::DistogramHead dh; dh.C = te.C; dh.bins = (int)M.meta("trunk.distogram.bins");
  dh.scale = M.flag("trunk.dialect.mlpDistogram") ? 0.5f : 1.f;
  if (M.has("trunk.distogram.hidden")) dh.Hd = (int)M.at("trunk.distogram.hiddenBias").length;
  g::af3::forEachParam(dh, has, load);

  g::af3::AtomBatch b;
  b.tokens = n; b.dense = sh.dense; b.subsets = sh.subsets; b.Q = sh.queries; b.K = sh.keys;
  b.t2q = gatherG(gatherOf("batch.tokenAtomsToQueries")); b.q2k = gatherG(gatherOf("batch.queriesToKeys"));
  b.q2t = gatherG(gatherOf("batch.queriesToTokenAtoms")); b.tq = gatherG(gatherOf("batch.tokensToQueries"));
  b.tk = gatherG(gatherOf("batch.tokensToKeys"));
  b.refPos = devReal(Fdev("batch.refPos"), atoms * 3); b.refMask = devReal(Fdev("batch.refMask"), atoms);
  b.refCharge = devReal(Fdev("batch.refCharge"), atoms); b.atomMask = devReal(Fdev("batch.predDenseAtomMask"), atoms);
  {
    std::vector<int> u(M.len("batch.refSpaceUid")); GK(cudaMemcpy(u.data(), Idev("batch.refSpaceUid"), u.size() * 4, cudaMemcpyDeviceToHost));
    b.uid = devReal(std::vector<double>(u.begin(), u.end()));
  }
  b.refElement = Idev("batch.refElement"); b.nameChars = Idev("batch.refAtomNameChars");

  MSA_DRAW = "prefix";
  float* refTf; GK(cudaMalloc(&refTf,(size_t)n*te.F*4)); GK(cudaMemset(refTf,0,(size_t)n*te.F*4));

  const double requestedMsa = M.meta("batch.numMsa");
  const double poolMsa = M.meta("batch.sequences");
  if (!(requestedMsa >= 1 && requestedMsa <= 2147483647 && requestedMsa == std::floor(requestedMsa)) ||
      !(poolMsa >= 1 && poolMsa <= 2147483647 && poolMsa == std::floor(poolMsa)))
    throw std::runtime_error("positive integral MSA depth and pool size required");
  Trunk t = makeTrunk(nullptr, (int)requestedMsa, false, refTf);
  te.pairedQuery = M.flag("trunk.dialect.msaPairedQueryRow") || (M.flag("trunk.dialect.msaPairedQueryRowAligned") && t.S > 1);
  g::af3::EmbedBatch eb{Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
                        Idev("batch.features.entityId"), Idev("batch.features.symId"),
                        M.has("batch.bondMatrix") ? devReal(Fdev("batch.bondMatrix"), nn) : nullptr,
                        M.has("batch.bondOrderMatrix") ? devReal(Fdev("batch.bondOrderMatrix"), nn) : nullptr,
                        t.msaRows, devReal(t.deletion, (size_t)t.S * n), n, t.S};

  g::real *esm = nullptr, *tfS = nullptr; int esmE = 0, outS = 0;
  if (chai) {
    const float* ef = esmEmbeddings(n, esmE, "");
    esm = devReal(ef, (size_t)n * esmE);
    outS = tfm.ct.structure.N; GK(cudaMalloc(&tfS, (size_t)n * outS * sizeof(g::real)));
    if (M.has("batch.declaredBondMatrix")) eb.declaredBonds = devReal(Fdev("batch.declaredBondMatrix"), nn);
    int chains = 1; { const int* asym = M.i("batch.features.asymId"); for (int k = 0; k < n; ++k) chains = std::max(chains, asym[k] + 1); }
    const size_t rows = (size_t)t.S * n;
    int* chainHit; CK(cudaMalloc(&chainHit, (size_t)t.S * chains * sizeof(int))); CK(cudaMemset(chainHit, 0, (size_t)t.S * chains * sizeof(int)));
    chaiChainHitK<<<blocks(rows), 256, 0, STREAM>>>(t.msaRows, t.msaMask, Idev("batch.features.asymId"), chainHit, rows, n, chains);
    g::real* F; GK(cudaMalloc(&F, rows * 41 * sizeof(g::real)));
    g::af3::chaiMsaFeatK<<<g::blocks(rows), 256, 0, STREAM>>>(t.msaRows, t.deletion, t.msaMask, Idev("batch.features.asymId"), chainHit,
      chains, M.has("batch.pairedRows") ? (int)M.meta("batch.pairedRows") : 0, M.has("batch.isLigand") ? Idev("batch.isLigand") : nullptr,
      M.has("batch.msaSource") ? Idev("batch.msaSource") : nullptr, F, rows, n);
    eb.chaiMsa = F;
  }
  const int* aatype = Idev("batch.aatype");
  g::real *profile = devReal(Fdev("batch.profile"), (size_t)n * 31), *delMean = devReal(Fdev("batch.deletionMean"), n);
  g::real *tf, *pair, *single, *msa, *logits;
  GK(cudaMalloc(&tf, (size_t)n * te.F * sizeof(g::real))); GK(cudaMalloc(&pair, nn * te.C * sizeof(g::real)));
  GK(cudaMalloc(&single, (size_t)n * te.Cs * sizeof(g::real))); GK(cudaMalloc(&msa, (size_t)t.S * n * te.Cm * sizeof(g::real)));
  GK(cudaMalloc(&logits, nn * dh.bins * sizeof(g::real)));
  printf("%s (%s), %d tokens, %d MSA rows: target_feat %d wide (encoder %d blocks), pair %d, single %d, msa %d x %d%s\n",
         family.c_str(), bundle.c_str(), n, t.S, te.F, nbE, te.C, te.Cs, te.Cm, te.msaWidth, te.fromSingle ? ", pair from s_init" : "");
  const g::af3::Dialect dl{M.flag("trunk.dialect.swapTransposedBias"), M.flag("trunk.dialect.triangleMulDivideByLength")};
  const bool doubleAdd = M.flag("trunk.dialect.msaDoubleAddPair");
  int nMsa = 0; while (M.has("trunk.msaBlocks." + std::to_string(nMsa) + ".pairChannels")) ++nMsa;
  std::vector<g::af3::MsaBlock> msaB(nMsa);
  for (int k = 0; k < nMsa; ++k) {
    const std::string pre = "trunk.msaBlocks." + std::to_string(k);
    g::af3::MsaBlock& b = msaB[k];
    b.updateFirst = M.flag("trunk.dialect.msaUpdateBeforeOuterProduct"); b.chai = M.flag("trunk.dialect.groupedOuterProduct");

    const int opmGroups = b.chai ? (int)M.meta(pre + ".outerProductMean.groups") : 1;
    g::af3::forEachParam(b, pre, (int)M.meta(pre + ".pairChannels"), (int)M.meta(pre + ".msaChannels"),
                         (int)M.meta(pre + ".pairAttention1.heads"), (int)M.meta(pre + ".pairAttention1.dimension"),
                         (int)M.meta(pre + ".msaAttention1.heads"), (int)M.meta(pre + ".msaAttention1.dimension"),
                         (int)M.meta(pre + ".outerProductMean.outerChannels"), opmGroups,
                         M.has(pre + ".outerProductMean.leftProjectionBias"), M.has(pre + ".pairAttention1.gatingQueryBias"), load);
    b.opm.biasAfterNorm = M.flag("trunk.dialect.opmBiasAfterNorm");
    b.att.chaiMask = M.flag("trunk.dialect.chaiMsaFeatures");
  }

  int nMix = 0; while (M.has("trunk.pairMixerBlocks." + std::to_string(nMix) + ".singleChannels")) ++nMix;
  int nPf = 0; while (M.has("trunk.pairformerBlocks." + std::to_string(nPf) + ".singleChannels")) ++nPf;
  nPf += nMix;
  std::vector<g::af3::Pairformer> pf(nPf);
  std::vector<int> pfC(nPf);
  for (int k = 0; k < nPf; ++k) {
    const std::string pre = k < nMix ? "trunk.pairMixerBlocks." + std::to_string(k) : "trunk.pairformerBlocks." + std::to_string(k - nMix);
    const int Cz = (int)M.meta(pre + ".pairChannels"), Cs = (int)M.meta(pre + ".singleChannels");
    pfC[k] = Cz;
    const bool grid = M.has(pre + ".pairAttention1.heads");
    g::af3::forEachParam(pf[k], pre, Cz, Cs, grid ? (int)M.meta(pre + ".pairAttention1.heads") : 0, grid ? (int)M.meta(pre + ".pairAttention1.dimension") : 0,
                         (int)M.meta(pre + ".singleAttention.heads"), (int)M.meta(pre + ".singleAttention.dimension"),
                         (int)(M.at(pre + ".pairTransition.transition1").length / (2 * (size_t)Cz * Cz)),
                         (int)(M.at(pre + ".singleTransition.transition1").length / (2 * (size_t)Cs * Cs)),
                         grid && M.has(pre + ".pairAttention1.gatingQueryBias"), true, load, grid, M.flag("trunk.dialect.parallelPairformer"));
    if (bf16 && !weightGrads && !pf[k].parallel) {
      pf[k].triIn.lnIn.saveBf = true;
      if (grid) { pf[k].grid1.ln.saveBf = true; pf[k].grid2.ln.saveBf = true; }
      pf[k].pairTrans.ln.saveBf = true;
    }
  }

  g::Linear mixIn, mixOut;
  const int Cn = nMix ? (int)M.meta("trunk.trunkPairChannels") : 0;
  if (nMix) {
    const int Cw = (int)M.meta("trunk.pairMixerBlocks.0.pairChannels");
    auto adapter = [&](g::Linear& l, const char* nm, int K, int N) {
      l.K = K; l.N = N; l.hasBias = false; l.trans = false; l.w.fanIn = K; load(nm, l.w, (size_t)K * N);
    };
    adapter(mixIn, "trunk.trunkPairIn", Cw, Cn); adapter(mixOut, "trunk.trunkPairOut", Cn, Cw);
  }

if(describe){
 printf("recycle_state_gradient=%s\n", detachRecycleState ? "detached" : "full");
 printf("family=%s targetFeatSum=%d targetFeatWidth=%d distogramBins=%d msaMixers=%d chai=%d\n",
        family.c_str(),(int)tfm.atomOnly,(int)te.F,(int)dh.bins,(int)nMix,(int)chai);
 printf("soft-input kernel: %s\n", tfm.atomOnly?"summed (boltzSoftDeltaK)":
        chai?"chai composed table (boltzSoftDeltaK on W W_trunk)":
        (te.F==447+(tfm.dnClass?2:0)?"concatenated (af3SoftForwardK)":"none: layout not covered"));
 fflush(stdout);return 0;
}

const bool summedFeature = tfm.atomOnly, concatenatedFeature = !tfm.atomOnly && te.F == 447 + (tfm.dnClass ? 2 : 0);

const bool chaiFeature = chai;
// Chai stores the 32 residue classes after nine source and deletion channels.
const g::real* designQueryWeights = te.msaW.w + (chaiFeature ? 9 * te.Cm : 0);
if(!summedFeature&&!concatenatedFeature&&!chaiFeature)
 throw std::runtime_error("Unsupported sequence-gradient architecture: family "+family+
   ", targetFeatSum "+std::to_string((int)tfm.atomOnly)+", width "+std::to_string((int)te.F)+
   ", bins "+std::to_string((int)dh.bins)+", msaMixers "+std::to_string((int)nMix)+
   " (--describe reports the layout)");
if(concatenatedFeature&&designBinCenters.empty())throw std::runtime_error("A concatenated target feature requires explicit design bin centers");

  g::af3::TemplateEmbedder templateModel;
  std::vector<g::af3::TemplateSlot> templateSlots;
  int templateCount=0;
  if(concatenatedFeature) {

  const std::string P = "trunk.template.";

  templateModel.fused = M.flag(P + "fused"); templateModel.outer = M.flag("template.outerResidual"); templateModel.chaiMask = M.flag("trunk.dialect.chaiTemplates");
  templateModel.d = g::af3::Dialect{M.flag("trunk.dialect.swapTransposedBias"), M.flag("trunk.dialect.triangleMulDivideByLength")};
  const int Ct = (int)M.meta(P + "channels"), Cq = (int)(M.at(P + "queryEmbeddingNormScale").length);

  const int inputWidth = (int)M.meta("template.featureWidth");
  const int width = (templateModel.fused && inputWidth == 0 && M.has(P + "aProjection"))
                      ? (int)(M.at(P + "aProjection").length / Ct) : inputWidth;
  const int bins = templateModel.fused ? 0 : (int)(M.at(P + "templatePairEmbedding0").length / Ct);
  int nb = 0; while (M.has(P + "blocks." + std::to_string(nb) + ".pairTransition.transition1")) ++nb;
  const std::string B0 = P + "blocks.0";
  const int Hp = (int)(M.at(B0 + ".pairAttention1.pairBiasProjection").length / Ct);
  const int Dp = (int)(M.at(B0 + ".pairAttention1.qProjection").length / Ct / Hp);
  const int pf = (int)(M.at(B0 + ".pairTransition.transition1").length / (2 * (size_t)Ct * Ct));
  const bool parallel = M.flag("trunk.dialect.parallelPairformer");
  const int tmplTriI = nb > 0 && M.has(B0 + ".triangleMultiplicationOutgoing.centerNormScale")
      ? (int)M.at(B0 + ".triangleMultiplicationOutgoing.centerNormScale").length : Ct;
  g::af3::forEachParam(templateModel, Cq, Ct, width, bins, nb, Hp, Dp, pf, M.has(B0 + ".pairAttention1.gatingQueryBias"), parallel, has, load, tmplTriI);

    templateCount=(int)M.meta("template.templates");

    if(skipTemplates){templateSlots.clear();templateCount=0;fprintf(stderr,"diagnostic: template term disabled\n");}
    else {

    if(g::af3::DIAGNOSE_NO_TEMPLATE_STACK)fprintf(stderr,"diagnostic: template stack disabled, slots and aggregation kept\n");
    int passes=(int)M.meta("template.passes");templateSlots.resize(passes);
    for(int k=0;k<passes;++k){
      std::string S="template."+std::to_string(k)+".";
      templateSlots[k].repeat=(g::real)M.meta(S+"repeat");
      if(M.has(S+"aatype"))templateSlots[k].aatype=Idev(S+"aatype");

      if(M.has(S+"distogramBin")){

        if(templateModel.fused)throw std::runtime_error("A fused template embedder has no distogram bins; its geometry is the sparse feature block");
        if(bins<1||(int)M.meta(S+"distogramBins")!=bins)
          throw std::runtime_error("Template distogram bin count does not match templatePairEmbedding0");
        if(M.at(S+"distogramBin").length!=nn||M.at(S+"pseudoBetaMask2d").length!=nn||
           M.at(S+"backboneMask2d").length!=nn||M.at(S+"unitVector").length!=3*nn)
          throw std::runtime_error("Template geometry is not [pairs] / [pairs, 3]");
        templateSlots[k].bin=Idev(S+"distogramBin");
        templateSlots[k].pb=devReal(Fdev(S+"pseudoBetaMask2d"),nn);
        templateSlots[k].bb=devReal(Fdev(S+"backboneMask2d"),nn);
        templateSlots[k].uv=devReal(Fdev(S+"unitVector"),3*nn);
      }
      if(M.has(S+"featuresIdx")){

        if(!concatenatedFeature||width<=0)throw std::runtime_error("Sparse template features need a fused embedder");
        const int K=(int)M.meta(S+"featuresK");
        if(K<1)throw std::runtime_error("Sparse template features need a positive column count");
        if(M.at(S+"featuresIdx").length!=(size_t)nn*K||M.at(S+"featuresVal").length!=(size_t)nn*K)
          throw std::runtime_error("Sparse template features are not [pairs, K]");
        g::real* dense=devReal(std::vector<double>((size_t)nn*width,0));
        g::design::scatterTemplateFeaturesK<<<g::blocks((size_t)nn*K),256,0,STREAM>>>(
          Idev(S+"featuresIdx"),devReal(Fdev(S+"featuresVal"),(size_t)nn*K),dense,nn,K,width);
        templateSlots[k].dense=dense;
      }
    }
  }
    }

  auto alloc = [&](size_t count){return devReal(std::vector<double>(count,0));};
  auto write = [&](const char* name,g::real* data,size_t count){std::vector<float> f(count);GK(cudaMemcpy(f.data(),data,count*4,cudaMemcpyDeviceToHost));std::ofstream o(output+"-"+name+".bin",std::ios::binary);o.write((char*)f.data(),f.size()*4);};
  std::vector<unsigned char> mask(n),target(n);for(int i=0;i<n;++i){mask[i]=M.i("batch.designMask")[i]!=0;target[i]=M.i("batch.targetMask")[i]!=0;}
  unsigned char *dm,*dt;GK(cudaMalloc(&dm,n));GK(cudaMalloc(&dt,n));GK(cudaMemcpy(dm,mask.data(),n,cudaMemcpyHostToDevice));GK(cudaMemcpy(dt,target.data(),n,cudaMemcpyHostToDevice));
  auto frozenMsa=alloc(n*20),composition=alloc(20);
  auto topResidueProfile=profileMode>=5?alloc(n*20):nullptr;
  auto seq=devReal(gauss(n*20,17,.1)),soft=alloc(n*20),pseudo=alloc(n*20),omit=alloc(20),base=alloc(n*te.F),dseq=alloc(n*20),dpseudo=alloc(n*20);
  auto seqMask=devReal(Fdev("batch.seqMask"),n),pairMask=devReal(t.pairMask,nn),msaMask=devReal(t.msaMask,(size_t)t.S*n);
  struct RecycleInput { g::real *pair, *single; };
  const size_t recyclePairBytes=nn*te.C*sizeof(g::real);
  const size_t recycleSingleBytes=(size_t)n*te.Cs*sizeof(g::real);
  const RecycleInput recycleInput{alloc(nn*te.C),alloc(n*te.Cs)};
  // Backward only needs the pair and single inputs to the intermediate passes.
  std::vector<RecycleInput> savedRecycleInputs;
  auto clearRecycleInput=[&]{
    GK(cudaMemsetAsync(recycleInput.pair,0,recyclePairBytes,STREAM));
    GK(cudaMemsetAsync(recycleInput.single,0,recycleSingleBytes,STREAM));
  };
  std::vector<g::real*> pairs(nMsa+nPf+1),singles(nPf+1),msas(nMsa+1);
  for(auto& v:pairs)v=alloc(nn*te.C);for(auto& v:singles)v=alloc(n*te.Cs);for(auto& v:msas)v=alloc((size_t)t.S*n*te.Cm);
  auto maps=alloc(3*nn),coef=alloc(3*nn),rows=alloc(n),dlog=alloc(nn*(size_t)dh.bins);

  auto mixOutBuf=nMix?alloc(nn*te.C):nullptr, narrowOut=nMix?alloc(nn*(size_t)Cn):nullptr;

  g::real *linearW=nullptr,*linearContact=nullptr,*linearPartial=nullptr;
  std::vector<double> upperEdge(dh.bins);

  std::vector<double> mid(dh.bins);
  if(dh.bins==64)for(int i=0;i<64;++i){double lo=i==0?1:2+20.*(i-1)/62,hi=i==63?27:2+20.*i/62;mid[i]=(lo+hi)/2;}
  else if(designBinCenters.empty())throw std::runtime_error(
    "A distogram with "+std::to_string((int)dh.bins)+" bins requires explicit design bin centres");
  if(!designBinCenters.empty()) {
    std::ifstream f(designBinCenters);if(!f)throw std::runtime_error("Cannot open design bin centers: "+designBinCenters);double x;
    for(int i=0;i<dh.bins;++i){if(!(f>>x)||!std::isfinite(x)||(i&&x<=mid[i-1]))throw std::runtime_error("Invalid design bin centers");mid[i]=x;}
    if(f>>x)throw std::runtime_error("Too many design bin centers");
  }
  if(!linearWeights.empty()){

    for(int b=0;b<dh.bins;++b)upperEdge[b]=b+1<dh.bins?(mid[b]+mid[b+1])/2:1e30;
    std::ifstream f(linearWeights);if(!f)throw std::runtime_error("Cannot open design linear weights: "+linearWeights);
    std::vector<double> w(nn);double x;
    for(size_t k=0;k<nn;++k){if(!(f>>x)||!std::isfinite(x))throw std::runtime_error("Invalid design linear weights");w[k]=x;}
    if(f>>x)throw std::runtime_error("Too many design linear weights");
    linearW=devReal(w);linearContact=alloc(nn);linearPartial=alloc(nn);
  }
  auto upper=linearWeights.empty()?nullptr:devReal(upperEdge);
  auto mids=devReal(mid);
  g::af3::EmbedSave es;
  g::af3::TemplateSave templateSave;

  g::af3::targetFeatForward(tfm,b,aatype,profile,delMean,base,esm);
  GK(cudaStreamSynchronize(STREAM));g::ARENA.reset();

  g::real *chaiRes=nullptr,*chaiProf=nullptr;
  if(chaiFeature){
    const int Cc=tfm.ct.C,Pc=tfm.ct.trunk.K-Cc,outF=tfm.ct.trunk.N;
    if(outF!=(int)te.F)throw std::runtime_error("chai-1 target_feat width disagrees with the trunk embedder");
    GK(cudaMalloc(&chaiRes,(size_t)31*outF*sizeof(g::real)));
    GK(cudaMalloc(&chaiProf,(size_t)32*outF*sizeof(g::real)));
    const g::real* Pfeat=tfm.ct.trunk.w.w+(size_t)Pc*outF;
    g::mm(tfm.ct.tok.w.w,Pfeat,chaiRes,31,Cc,outF);
    g::mm(tfm.ct.prof.w,Pfeat,chaiProf,32,Cc,outF);
    GK(cudaStreamSynchronize(STREAM));
  }
  bool captureBlocks=false,holdMsa=false,wantBackward=false;
  StageProfile profiler;profiler.enabled=profileStages;
  size_t freeBytes,totalBytes;GK(cudaMemGetInfo(&freeBytes,&totalBytes));
  const size_t reserveBytes=std::max((size_t)(autoActivationCache?12:8)<<30,nn*(size_t)te.C*sizeof(g::real)*128);
  const size_t availBytes=freeBytes>reserveBytes?freeBytes-reserveBytes:(size_t)0;
  const size_t requestedBytes=autoActivationCache
      ? std::min((size_t)48<<30,(size_t)((double)freeBytes*0.60))
      : activationCacheMb*((size_t)1<<20);
  const size_t cacheBudget=std::min(requestedBytes,availBytes);
  size_t cacheBytes=0;bool cacheReported=false;
  std::vector<g::af3::PairformerSave> pfSaved(nPf);
  std::vector<g::af3::MsaSave> msaSaved(nMsa);
  std::vector<unsigned char> pfCached(nPf),msaCached(nMsa);
  auto retainBlock=[&](const g::Arena::Mark& mark){
    const size_t bytes=g::ARENA.used-mark.used;
    if(wantBackward&&!recycles&&cacheBytes+bytes<=cacheBudget){cacheBytes+=bytes;return true;}
    g::ARENA.rewind(mark);return false;
  };
  float wi=1,wa=.5,wh=-.15,ci=21,ca=14;int ki=2,ka=4;bool perPos=true;

  auto trunkPass=[&](const RecycleInput& input, int pass){
      eb.firstPass=pass==0;
      es=g::af3::trunkEmbedForward(te,eb,tf,input.pair,input.single,pairs[0],singles[0],msas[0]);
      if(!templateSlots.empty())templateSave=g::af3::templateForward(templateModel,templateSlots,templateCount,pairs[0],pairMask,n,pairs[0]);
      if(!holdMsa)GK(cudaMemcpyAsync(frozenMsa,pseudo,n*20*sizeof(g::real),cudaMemcpyDeviceToDevice,STREAM));
      g::design::msaSoftDeltaK<<<g::blocks(t.S*n*te.Cm),256,0,STREAM>>>(msas[0],frozenMsa,t.msaRows,dm,designQueryWeights,n,te.Cm,t.S,msaMode>=2,msaMode==2,vocabOffset,vocabSize);
      for(int k=0;k<nMsa;++k){
        auto mark=g::ARENA.mark();
        auto saved=g::af3::msaForward(msaB[k],dl,msas[k],pairs[k],msaMask,pairMask,pairMask,seqMask,msas[k+1],pairs[k+1],t.S,n);
        if(captureBlocks){write(("msa-block-"+std::to_string(k)+"-post-opm").c_str(),saved.pairA,nn*te.C);write(("msa-block-"+std::to_string(k)+"-msa").c_str(),msas[k+1],t.S*n*te.Cm);write(("msa-block-"+std::to_string(k)+"-pair").c_str(),pairs[k+1],nn*te.C);}
        msaCached[k]=retainBlock(mark);if(msaCached[k])msaSaved[k]=saved;
      }
      captureBlocks=false;
      if(doubleAdd)g::add(pairs[nMsa],pairs[0],nn*te.C);
      for(int k=0;k<nPf;++k){
        auto mark=g::ARENA.mark();
        auto saved=g::af3::pairformerForward(pf[k],dl,pairs[nMsa+k],singles[k],pairMask,pairMask,seqMask,nullptr,pairs[nMsa+k+1],singles[k+1],n);
        pfCached[k]=retainBlock(mark);if(pfCached[k])pfSaved[k]=saved;
        if(nMix&&k+1==nMix){
          GK(cudaMemcpyAsync(mixOutBuf,pairs[nMsa+k+1],nn*te.C*sizeof(g::real),cudaMemcpyDeviceToDevice,STREAM));
          mixIn.forward(mixOutBuf,pairs[nMsa+k+1],nn);
        }
      }
      if(nMix){
        GK(cudaMemcpyAsync(narrowOut,pairs.back(),nn*(size_t)Cn*sizeof(g::real),cudaMemcpyDeviceToDevice,STREAM));
        mixOut.forward(narrowOut,pairs.back(),nn);
      }
  };

  g::design::DistanceRestraints restraints;
  restraints.load(restraintFile, n, mid);
  if(!restraintFile.empty() && !linearWeights.empty()) throw std::runtime_error("Linear diagnostic and distance restraints cannot be combined");
  auto forward=[&]{
    StageTimer timer(profiler,"forward");
    g::ARENA.reset();cacheBytes=0;
    std::fill(pfCached.begin(),pfCached.end(),0);std::fill(msaCached.begin(),msaCached.end(),0);

    if(tfm.atomOnly)g::design::boltzSoftDeltaK<<<g::blocks(n*te.F),256,0,STREAM>>>(base,pseudo,aatype,profile,dm,tfm.sum.res.w,tfm.sum.prof.w,tf,n,te.F,false,vocabOffset,vocabSize);
    if(topResidueProfile)
      g::design::topResidueProfileK<<<g::blocks(n),256,0,STREAM>>>(pseudo,dm,topResidueProfile,n,vocabSize);
    if(profileMode==2)g::design::binderCompositionK<<<1,32,0,STREAM>>>(pseudo,dm,composition,n,msaMode==2,vocabSize);
    if(chaiFeature){
      // Apply each profile mode through the same delta path. This keeps the
      // forward values identical for detached and differentiable profiles,
      // and implements the mean and zero modes rather than retaining a frozen profile.
      g::design::boltzSoftDeltaK<<<g::blocks(n*te.F),256,0,STREAM>>>(base,pseudo,aatype,profile,dm,chaiRes,chaiProf,tf,n,te.F,false,vocabOffset,vocabSize);
      if(profileMode)
        g::design::profileDeltaK<<<g::blocks(n*te.F),256,0,STREAM>>>(tf,topResidueProfile?topResidueProfile:pseudo,composition,profile,dm,chaiProf,n,te.F,profileMode,vocabOffset,vocabSize);
    }
    if(!tfm.atomOnly&&!chaiFeature)g::design::af3SoftForwardK<<<g::blocks(n*te.F),256,0,STREAM>>>(base,pseudo,dm,composition,tf,n,te.F,profileMode,topResidueProfile,vocabOffset,vocabSize);
    if(tfm.atomOnly&&profileMode)g::design::profileDeltaK<<<g::blocks(n*te.F),256,0,STREAM>>>(tf,topResidueProfile?topResidueProfile:pseudo,composition,profile,dm,tfm.sum.prof.w,n,te.F,profileMode,vocabOffset,vocabSize);

    if(recycles)clearRecycleInput();
    trunkPass(recycleInput,0);
    for(int rc=1;rc<=recycles;++rc){
      const auto& input=wantBackward && !detachRecycleState && rc<recycles ? savedRecycleInputs[rc-1] : recycleInput;
      GK(cudaMemcpyAsync(input.pair,pairs.back(),recyclePairBytes,cudaMemcpyDeviceToDevice,STREAM));
      GK(cudaMemcpyAsync(input.single,singles.back(),recycleSingleBytes,cudaMemcpyDeviceToDevice,STREAM));
      g::ARENA.reset();
      trunkPass(input,rc);
    }
    g::af3::distogramForward(dh,pairs.back(),n,logits);
    if(linearW){
      g::design::linearContactForwardK<<<g::blocks(nn),256,0,STREAM>>>(logits,upper,linearW,linearContact,linearPartial,(int)nn,dh.bins);
      return;
    }
    g::design::contactMapsK<<<g::blocks(nn),256,0,STREAM>>>(logits,mids,maps,n,dh.bins,ci,ca);
    g::design::selectContactsK<<<g::blocks(n),256,0,STREAM>>>(maps,dm,dt,coef,rows,n,perPos,wi,wa,wh,ki,ka);
    restraints.forward(logits,mids,n,dh.bins);
  };
  auto backward=[&]{
    StageTimer timer(profiler,"backward");
    if(g::WEIGHT_GRADS) ps.zeroGrad();
    if(linearW)
      g::design::linearContactBackwardK<<<g::blocks(nn*(size_t)dh.bins),256,0,STREAM>>>(logits,upper,linearW,linearContact,dlog,(int)nn,dh.bins);
    else
      g::design::contactBackwardK<<<g::blocks(nn),256,0,STREAM>>>(logits,mids,maps,coef,dlog,n,dh.bins,ci,ca);
    restraints.backward(logits,mids,dlog,n,dh.bins);
    auto dp=g::ARENA.zeros(nn*te.C),ds=g::ARENA.zeros(n*te.Cs);
    auto dpNext=g::ARENA.get(nn*te.C),dsNext=g::ARENA.get(n*te.Cs);
    g::af3::distogramBackward(dh,pairs.back(),n,dlog,dp);
    auto dtf=g::ARENA.zeros(n*te.F);
    auto dmsa=g::ARENA.zeros((size_t)t.S*n*te.Cm);
    auto dmsaNext=g::ARENA.get((size_t)t.S*n*te.Cm);

    // With a detached state the final pass still sees the recycled inputs, but
    // only its direct dependence on the sequence contributes to the gradient.
    const bool unroll = recycles > 0 && !detachRecycleState;
    auto dmsaAll=unroll?g::ARENA.zeros((size_t)t.S*n*te.Cm):dmsa;
    auto dprevP=unroll?g::ARENA.zeros(nn*te.C):nullptr;
    auto dprevS=unroll?g::ARENA.zeros(n*te.Cs):nullptr;
    const int firstBackwardPass = unroll ? 0 : recycles;
    for(int rc=recycles;rc>=firstBackwardPass;--rc){
      if(nMix){
        g::Scratch sc;
        auto dn=g::ARENA.zeros(nn*(size_t)Cn);
        mixOut.backward(narrowOut,dp,dn,nn);
        GK(cudaMemsetAsync(dp,0,recyclePairBytes,STREAM));
        GK(cudaMemcpyAsync(dp,dn,nn*(size_t)Cn*sizeof(g::real),cudaMemcpyDeviceToDevice,STREAM));
      }
      bool dpbActive = false;
      g::bf* dpb = nullptr;
      for(int k=nPf;k-->0;){
        if(nMix&&k+1==nMix){
          if(dpbActive){g::bfToFK<<<g::blocks(nn*(size_t)pfC[k+1]),256,0,STREAM>>>(dpb,dp,nn*(size_t)pfC[k+1]);dpbActive=false;}
          g::Scratch sc;auto dw=g::ARENA.zeros(nn*te.C);
          mixIn.backward(mixOutBuf,dp,dw,nn);
          GK(cudaMemcpyAsync(dp,dw,nn*te.C*sizeof(g::real),cudaMemcpyDeviceToDevice,STREAM));
        }

        const size_t Cz=(size_t)pfC[k];
        const bool useBfChain = g::BF16 && !pf[k].parallel;
        if(useBfChain && !dpbActive){
          if(!dpb)dpb=g::bfGet(nn*te.C);
          g::toBf(dp,dpb,nn*Cz);
          dpbActive=true;
        } else if(!useBfChain && dpbActive){
          g::bfToFK<<<g::blocks(nn*Cz),256,0,STREAM>>>(dpb,dp,nn*Cz);
          dpbActive=false;
        }
        g::Scratch sc;
        g::af3::PairformerSave saved;
        if(pfCached[k])saved=pfSaved[k];
        else {StageTimer timer(profiler,"pairformer-recompute");auto op=g::ARENA.get(nn*Cz),os=g::ARENA.get(n*te.Cs);saved=g::af3::pairformerForward(pf[k],dl,pairs[nMsa+k],singles[k],pairMask,pairMask,seqMask,nullptr,op,os,n);}
        if(useBfChain){
          {StageTimer timer(profiler,"pairformer-backward");g::af3::pairformerBackwardBfInPlace(pf[k],dl,saved,pairMask,pairMask,seqMask,dpb,ds,dsNext,nullptr);}
          if(pf[k].hasSingle)std::swap(ds,dsNext);
        } else {
          GK(cudaMemsetAsync(dpNext,0,nn*Cz*sizeof(g::real),STREAM));
          GK(cudaMemsetAsync(dsNext,0,recycleSingleBytes,STREAM));
          {StageTimer timer(profiler,"pairformer-backward");g::af3::pairformerBackward(pf[k],dl,saved,pairMask,pairMask,seqMask,dp,ds,dpNext,dsNext,nullptr);}
          std::swap(dp,dpNext);std::swap(ds,dsNext);
        }
      }
      if(dpbActive){g::bfToFK<<<g::blocks(nn*te.C),256,0,STREAM>>>(dpb,dp,nn*te.C);dpbActive=false;}
      auto dz=doubleAdd?g::cloneR(dp,nn*te.C):nullptr;
      GK(cudaMemsetAsync(dmsa,0,(size_t)t.S*n*te.Cm*sizeof(g::real),STREAM));
      for(int k=nMsa;k-->0;){
        g::Scratch sc;g::af3::MsaSave saved;
        if(msaCached[k])saved=msaSaved[k];
        else {StageTimer timer(profiler,"msa-recompute");auto om=g::ARENA.get((size_t)t.S*n*te.Cm),op=g::ARENA.get(nn*te.C);saved=g::af3::msaForward(msaB[k],dl,msas[k],pairs[k],msaMask,pairMask,pairMask,seqMask,om,op,t.S,n);}
        GK(cudaMemsetAsync(dpNext,0,recyclePairBytes,STREAM));
        GK(cudaMemsetAsync(dmsaNext,0,(size_t)t.S*n*te.Cm*sizeof(g::real),STREAM));
        {StageTimer timer(profiler,"msa-backward");g::af3::msaBackward(msaB[k],dl,saved,msaMask,pairMask,pairMask,seqMask,dmsa,dp,dmsaNext,dpNext);}
        std::swap(dp,dpNext);std::swap(dmsa,dmsaNext);}
      if(dz)g::add(dp,dz,nn*te.C);
      if(!templateSlots.empty()){auto incoming=g::cloneR(dp,nn*te.C);g::af3::templateBackward(templateModel,templateSlots,templateSave,pairMask,incoming,dp);}
      g::af3::trunkEmbedBackward(te,eb,es,tf,dp,ds,dmsa,dtf,rc?dprevP:nullptr,rc?dprevS:nullptr);
      if(unroll)g::add(dmsaAll,dmsa,(size_t)t.S*n*te.Cm);
      if(rc>firstBackwardPass){
        if(rc==1)clearRecycleInput();
        const auto& input=rc==1 ? recycleInput : savedRecycleInputs[rc-2];
        trunkPass(input,rc-1);
        GK(cudaMemcpyAsync(dp,dprevP,recyclePairBytes,cudaMemcpyDeviceToDevice,STREAM));
        GK(cudaMemcpyAsync(ds,dprevS,recycleSingleBytes,cudaMemcpyDeviceToDevice,STREAM));
        GK(cudaMemsetAsync(dprevP,0,recyclePairBytes,STREAM));
        GK(cudaMemsetAsync(dprevS,0,recycleSingleBytes,STREAM));
      }
    }
    if(tfm.atomOnly)g::design::boltzSoftBackwardK<<<g::blocks(n*20),256,0,STREAM>>>(dtf,dm,tfm.sum.res.w,tfm.sum.prof.w,dpseudo,n,te.F,profileMode==1||profileMode==6,vocabOffset,vocabSize);
    else if(chaiFeature)g::design::boltzSoftBackwardK<<<g::blocks(n*20),256,0,STREAM>>>(dtf,dm,chaiRes,chaiProf,dpseudo,n,te.F,profileMode==1||profileMode==6,vocabOffset,vocabSize);
    else g::design::af3SoftBackwardK<<<g::blocks(n*20),256,0,STREAM>>>(dtf,dm,dpseudo,n,te.F,profileMode,vocabOffset,vocabSize);
    if(msaMode==0||msaMode==4)g::design::msaSoftBackwardK<<<g::blocks(n*20),256,0,STREAM>>>(unroll?dmsaAll:dmsa,dm,designQueryWeights,dpseudo,n,te.Cm,t.S,msaMode==4,vocabOffset,vocabSize);

  };

  uint32_t hello[6]={0x50484355,5,(uint32_t)n,(uint32_t)msaMode,(uint32_t)profileMode,(uint32_t)t.S};writeExact(response,hello,sizeof(hello));
  std::vector<float> requestSequence(n*20),gradient(n*20),rowValues(linearW?nn:(size_t)n);
  cudaGraphExec_t executable=nullptr;
  std::vector<float> capturedCoefficients;
  std::vector<int32_t> capturedCounts;
  uint32_t capturedCommand=0;
  while(true){
    uint32_t command;if(!readExact(&command,4)||command==0)break;
    if(command!=1&&command!=2)throw std::runtime_error("unknown command");
    profiler.reset();wantBackward=command==1;
    float coefficients[5];int32_t counts[3];
    if(!readExact(coefficients,sizeof(coefficients))||!readExact(counts,sizeof(counts))||!readExact(requestSequence.data(),requestSequence.size()*4))throw std::runtime_error("incomplete request");
    for(float x:coefficients)if(!std::isfinite(x))throw std::runtime_error("nonfinite coefficient");
    for(float x:requestSequence)if(!std::isfinite(x))throw std::runtime_error("nonfinite sequence");
    wi=coefficients[0];wa=coefficients[1];wh=coefficients[2];ci=coefficients[3];ca=coefficients[4];ki=counts[0];ka=counts[1];perPos=counts[2];
    if(ki<1||ka<1||ci<=1.5||ca<=1.5||ci>27||ca>27)throw std::runtime_error("unsupported contact settings");
    // Allocate checkpoints outside graph capture and only for gradient requests.
    if(wantBackward && !detachRecycleState && recycles>1 && savedRecycleInputs.empty()){
      savedRecycleInputs.resize(recycles-1);
      for(auto& input:savedRecycleInputs){
        GK(cudaMalloc(&input.pair,recyclePairBytes));
        GK(cudaMalloc(&input.single,recycleSingleBytes));
      }
    }
    GK(cudaMemcpyAsync(pseudo,requestSequence.data(),requestSequence.size()*4,cudaMemcpyHostToDevice,STREAM));
    const std::vector<float> currentCoefficients(coefficients,coefficients+5);
    const std::vector<int32_t> currentCounts(counts,counts+3);
    if(useGraph){
      if(!executable||capturedCommand!=command||capturedCoefficients!=currentCoefficients||capturedCounts!=currentCounts){
        if(executable){GK(cudaGraphExecDestroy(executable));executable=nullptr;}

        forward();if(command==1)backward();GK(cudaStreamSynchronize(STREAM));
        GK(cudaStreamBeginCapture(STREAM,cudaStreamCaptureModeThreadLocal));
        forward();if(command==1)backward();
        cudaGraph_t graph;GK(cudaStreamEndCapture(STREAM,&graph));
        GK(cudaGraphInstantiate(&executable,graph,0));GK(cudaGraphDestroy(graph));
        capturedCommand=command;capturedCoefficients=currentCoefficients;capturedCounts=currentCounts;
      }
      GK(cudaGraphLaunch(executable,STREAM));
    }else{forward();if(command==1)backward();}
    GK(cudaGetLastError());GK(cudaStreamSynchronize(STREAM));
    profiler.report();
    if(wantBackward&&!cacheReported&&(useActivationCache||profileStages)){
      int pc=0,mc=0;for(auto x:pfCached)pc+=x;for(auto x:msaCached)mc+=x;
      fprintf(stderr,"ACTIVATION_CACHE pairformer=%d/%d msa=%d/%d retained_bytes=%zu budget_bytes=%zu arena_bytes=%zu\n",pc,nPf,mc,nMsa,cacheBytes,cacheBudget,g::ARENA.held());cacheReported=true;
    }
    GK(cudaMemcpy(rowValues.data(),linearW?linearPartial:rows,rowValues.size()*4,cudaMemcpyDeviceToHost));
    double sum=0;for(float x:rowValues)sum+=x;float loss=sum+restraints.loss();
    if(!std::isfinite(loss))throw std::runtime_error("nonfinite loss");
    writeExact(response,&loss,4);
    if(command==1){GK(cudaMemcpy(gradient.data(),dpseudo,gradient.size()*4,cudaMemcpyDeviceToHost));writeExact(response,gradient.data(),gradient.size()*4);}
  }
  if(executable)GK(cudaGraphExecDestroy(executable));
  for(const auto& input:savedRecycleInputs){
    GK(cudaFree(input.pair));
    GK(cudaFree(input.single));
  }
  close(response);return 0;
}
