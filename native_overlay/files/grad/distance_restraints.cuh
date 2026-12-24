#pragma once

#include "design_loss.cuh"
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace grad::design {

// A group is an any-of set of residue pairs with one allowed distance interval.
// Contacts and motif distances contain one pair. A pocket residue can contact
// any binder residue. The best symmetric probability is used, with the exact
// subgradient of that choice. Final coordinate checks remain a separate gate.
struct DistanceGroup {
  int begin, end;
  real lower, upper, weight;
};

__device__ inline real intervalProbability(const real* x, const real* mids,
                                           int bins, real lower, real upper) {
  real maximum = -INFINITY;
  for (int b = 0; b < bins; ++b) maximum = fmax(maximum, x[b]);
  real total = 0, inside = 0;
  for (int b = 0; b < bins; ++b) {
    real value = exp(x[b] - maximum);
    total += value;
    if (mids[b] >= lower && mids[b] <= upper) inside += value;
  }
  return inside / total;
}

__global__ void distanceRestraintForwardK(const real* logits, const real* mids,
    const DistanceGroup* groups, const int2* pairs, int* selected, real* probability,
    real* losses, int count, int n, int bins) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  DistanceGroup group = groups[index];
  int best = group.begin;
  real p = -1;
  for (int k = group.begin; k < group.end; ++k) {
    int2 pair = pairs[k];
    real forward = intervalProbability(logits + ((size_t)pair.x * n + pair.y) * bins,
                                       mids, bins, group.lower, group.upper);
    real reverse = intervalProbability(logits + ((size_t)pair.y * n + pair.x) * bins,
                                       mids, bins, group.lower, group.upper);
    real value = (forward + reverse) * real(.5);
    if (value > p) { p = value; best = k; }
  }
  selected[index] = best;
  probability[index] = p;
  losses[index] = -group.weight * log(p + real(1e-8));
}

__global__ void distanceRestraintBackwardK(const real* logits, const real* mids,
    const DistanceGroup* groups, const int2* pairs, const int* selected,
    const real* probability, real* derivative, int count, int n, int bins) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (size_t)count * 2 * bins) return;
  int b = index % bins, direction = (index / bins) % 2, g = index / (2 * bins);
  DistanceGroup group = groups[g];
  int2 pair = pairs[selected[g]];
  size_t offset = ((size_t)(direction ? pair.y : pair.x) * n +
                   (direction ? pair.x : pair.y)) * bins;
  const real* x = logits + offset;
  real maximum = -INFINITY;
  for (int k = 0; k < bins; ++k) maximum = fmax(maximum, x[k]);
  real total = 0;
  for (int k = 0; k < bins; ++k) total += exp(x[k] - maximum);
  real soft = exp(x[b] - maximum) / total;
  real p = intervalProbability(x, mids, bins, group.lower, group.upper);
  real allowed = mids[b] >= group.lower && mids[b] <= group.upper ? real(1) : real(0);
  real value = group.weight * real(.5) * soft * (p - allowed) /
               (probability[g] + real(1e-8));
  atomicAdd(derivative + offset + b, value);
}

class DistanceRestraints {
  DistanceGroup* groups_ = nullptr;
  int2* pairs_ = nullptr;
  int* selected_ = nullptr;
  real *probability_ = nullptr, *losses_ = nullptr;
  int count_ = 0;

public:
  DistanceRestraints() = default;
  DistanceRestraints(const DistanceRestraints&) = delete;
  DistanceRestraints& operator=(const DistanceRestraints&) = delete;
  ~DistanceRestraints() {
    cudaFree(groups_); cudaFree(pairs_); cudaFree(selected_);
    cudaFree(probability_); cudaFree(losses_);
  }

  void load(const std::string& path, int n, const std::vector<double>& mids) {
    if (path.empty()) return;
    std::ifstream input(path);
    std::string magic; int version, count;
    if (!(input >> magic >> version >> count) || magic != "PH_DISTANCE_RESTRAINTS" ||
        version != 1 || count < 1 || count > 100000)
      throw std::runtime_error("Invalid distance restraint header");
    std::vector<DistanceGroup> groups;
    std::vector<int2> pairs;
    for (int g = 0; g < count; ++g) {
      double lower, upper, weight; int members;
      if (!(input >> lower >> upper >> weight >> members) ||
          !std::isfinite(lower) || !std::isfinite(upper) || !std::isfinite(weight) ||
          lower < 0 || upper <= lower || weight <= 0 || members < 1 ||
          members > n * n || pairs.size() + members > 1000000)
        throw std::runtime_error("Invalid distance restraint group");
      bool covered = false;
      for (double mid : mids) covered |= mid >= lower && mid <= upper;
      if (!covered) throw std::runtime_error("Restraint interval contains no model distance bins");
      DistanceGroup group{(int)pairs.size(), (int)pairs.size() + members,
                          (real)lower, (real)upper, (real)weight};
      groups.push_back(group);
      for (int k = 0; k < members; ++k) {
        int i, j;
        if (!(input >> i >> j) || i < 0 || j < 0 || i >= n || j >= n || i == j)
          throw std::runtime_error("Invalid distance restraint token pair");
        pairs.push_back(make_int2(i, j));
      }
    }
    std::string extra;
    if (input >> extra) throw std::runtime_error("Trailing distance restraint data");
    count_ = count;
    GK(cudaMalloc(&groups_, groups.size() * sizeof(DistanceGroup)));
    GK(cudaMalloc(&pairs_, pairs.size() * sizeof(int2)));
    GK(cudaMalloc(&selected_, count * sizeof(int)));
    GK(cudaMalloc(&probability_, count * sizeof(real)));
    GK(cudaMalloc(&losses_, count * sizeof(real)));
    GK(cudaMemcpy(groups_, groups.data(), groups.size() * sizeof(DistanceGroup), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(pairs_, pairs.data(), pairs.size() * sizeof(int2), cudaMemcpyHostToDevice));
  }

  void forward(const real* logits, const real* mids, int n, int bins) {
    if (count_) distanceRestraintForwardK<<<blocks(count_),256,0,STREAM>>>(
        logits, mids, groups_, pairs_, selected_, probability_, losses_, count_, n, bins);
  }
  void backward(const real* logits, const real* mids, real* derivative, int n, int bins) {
    if (count_) distanceRestraintBackwardK<<<blocks((size_t)count_*2*bins),256,0,STREAM>>>(
        logits, mids, groups_, pairs_, selected_, probability_, derivative, count_, n, bins);
  }
  double loss() const {
    if (!count_) return 0;
    std::vector<real> values(count_);
    GK(cudaMemcpy(values.data(), losses_, values.size() * sizeof(real), cudaMemcpyDeviceToHost));
    double total = 0;
    for (real value : values) total += value;
    return total;
  }
};
}
