#include "distance_restraints.cuh"
#include <cstdio>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  using namespace grad;
  init();
  constexpr int n = 4, bins = 4, size = n*n*bins;
  std::vector<double> centers{2, 4, 8, 16};
  std::vector<real> x(size), mids(centers.begin(), centers.end());
  for (int i = 0; i < size; ++i) x[i] = real(std::sin(i * .7) + .03*i);
  real *device, *deviceMids, *derivative;
  GK(cudaMalloc(&device, size*sizeof(real)));
  GK(cudaMalloc(&deviceMids, bins*sizeof(real)));
  GK(cudaMalloc(&derivative, size*sizeof(real)));
  GK(cudaMemcpy(deviceMids, mids.data(), bins*sizeof(real), cudaMemcpyHostToDevice));
  design::DistanceRestraints restraints;
  restraints.load(argv[1], n, centers);
  auto evaluate = [&] {
    GK(cudaMemcpy(device, x.data(), size*sizeof(real), cudaMemcpyHostToDevice));
    restraints.forward(device, deviceMids, n, bins);
    GK(cudaStreamSynchronize(STREAM));
    return restraints.loss();
  };
  double loss = evaluate();
  GK(cudaMemset(derivative, 0, size*sizeof(real)));
  restraints.backward(device, deviceMids, derivative, n, bins);
  GK(cudaStreamSynchronize(STREAM));
  std::vector<real> gradient(size);
  GK(cudaMemcpy(gradient.data(), derivative, size*sizeof(real), cudaMemcpyDeviceToHost));
  double maximum = 0;
  for (int i = 0; i < size; ++i) {
    real original = x[i], eps = real(.002);
    x[i] = original + eps; double plus = evaluate();
    x[i] = original - eps; double minus = evaluate();
    x[i] = original;
    double finiteDifference = (plus-minus)/(2*eps);
    maximum = std::max(maximum, std::abs(finiteDifference-gradient[i]));
  }
  std::printf("distance restraint loss=%.8f maximum finite-difference error=%.8g\n", loss, maximum);
  cudaFree(device); cudaFree(deviceMids); cudaFree(derivative);
  return !std::isfinite(loss) || maximum > .002 ? 1 : 0;
}
