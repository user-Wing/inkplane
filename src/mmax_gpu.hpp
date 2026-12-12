#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

namespace mmax {
using Trainer = void (*)(const std::vector<uint16_t>&, std::vector<float>&);
constexpr unsigned stride = 196, batch = 512, weightsPerBand = 272 * 64;
constexpr unsigned scratchBytes = 4 * 4 * (weightsPerBand * 3 + batch * 272);

// Four independent band models share a dispatch. Keep the activations, gradients
// and both Adam moments on the device for the whole fit.
template<class Dispatch, class Flush>
void train(size_t halves, Dispatch dispatch, Flush flush) {
  const unsigned count = unsigned(halves / (4 * stride));
  const unsigned steps = 12 * (count / batch);
  for (unsigned i = 0; i < steps; ++i) {
    const float rate = .003f * (1.f - .93f * float(i) / steps);
    uint32_t p[8] = {count, (i * batch) % count, 0, 0};
    std::memcpy(&p[3], &rate, 4);
    dispatch(0, p, 1, batch / 64, 4);
    p[2] = 1;
    dispatch(0, p, 1, batch / 64, 4);
    dispatch(1, p, batch / 64, 1, 4);
    dispatch(2, p, 1, batch / 64, 4);
    dispatch(3, p, 2, 9, 4);
    if (i % 32 == 31 || i + 1 == steps) flush();
  }
}
}  // namespace mmax

void trainMmax12(const std::vector<uint16_t>& samples, std::vector<float>& weights);
void trainMmax11(const std::vector<uint16_t>& samples, std::vector<float>& weights);
void trainMmaxAuto(const std::vector<uint16_t>& samples, std::vector<float>& weights);
void trainMmaxVk(const std::vector<uint16_t>& samples, std::vector<float>& weights);
