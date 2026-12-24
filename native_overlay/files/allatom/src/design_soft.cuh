
#pragma once
inline float* PH_SOFT = nullptr;
inline int* PH_MASK = nullptr;
inline void phClearSoft() {
  if (PH_SOFT) CK(cudaFree(PH_SOFT));
  if (PH_MASK) CK(cudaFree(PH_MASK));
  PH_SOFT = nullptr; PH_MASK = nullptr;
}
inline void phLoadSoft(const std::string& path) {
  phClearSoft();
  if (path.empty()) return;
  if (M.flag("trunk.dialect.chaiTokenEmbedding") || mg::WORLD > 1)
    throw std::runtime_error("soft protein initialization requires a single-GPU AF3-family model without a language-model tower");
  const int n = (int)M.meta("batch.tokens");
  const int* asym = M.i("batch.asymId");
  const int* aa = M.i("batch.aatype");
  std::ifstream in(path); std::string magic; int count = 0;
  if (!(in >> magic >> count) || magic != "PH_SOFT_V1" || count < 1 || count > n)
    throw std::runtime_error("invalid soft sequence header");
  int actual = 0; for (int i = 0; i < n; ++i) if (asym[i] == 1) ++actual;
  if (actual != count) throw std::runtime_error("soft sequence length differs from binder chain");
  std::vector<float> soft((size_t)n * 20, 0.f); std::vector<int> mask(n, 0);
  for (int i = 0; i < n; ++i) if (asym[i] == 1) {
    if (aa[i] < 0 || aa[i] > 20) throw std::runtime_error("soft sequence requires protein binder");
    if (!(in >> mask[i]) || (mask[i] != 0 && mask[i] != 1)) throw std::runtime_error("invalid soft mask");
    double sum = 0;
    for (int a = 0; a < 20; ++a) {
      float& v = soft[(size_t)i * 20 + a];
      if (!(in >> v) || !std::isfinite(v) || v < 0 || v > 1) throw std::runtime_error("invalid soft probability");
      sum += v;
    }
    if (std::abs(sum - 1.) > 2e-6) throw std::runtime_error("soft probabilities must sum to one");
  }
  std::string extra; if (in >> extra) throw std::runtime_error("trailing soft sequence data");
  PH_SOFT = upload(soft.data(), soft.size());
  PH_MASK = dallocT<int>(n);
  CK(cudaMemcpyAsync(PH_MASK, mask.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
  CK(cudaStreamSynchronize(STREAM));
}
__global__ void phMsaSoftK(float* msa, const int* rows, const float* weights,
                          const float* soft, const int* mask, size_t count, int n, int C) {
  size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= count * C) return;
  size_t row = j / C; int c = j % C, token = row % n;
  if (!mask[token]) return;
  int code = rows[row]; float delta = 0;
  for (int a = 0; a < 20; ++a) delta += soft[(size_t)token * 20 + a] * weights[(size_t)a * C + c];
  if (code >= 0 && code < 32) delta -= weights[(size_t)code * C + c];
  msa[j] += delta;
}
