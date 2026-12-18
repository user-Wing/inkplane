#pragma once
#include <functional>
#include <vector>
#include <cstdint>

// The host solves each small triangular system. The device accumulates
// weighted Gram matrices and computes the exact integer symbols.
using SolveLossless = std::function<void(const float* gram, int* coefficients, bool packed)>;
namespace ilb {
constexpr uint32_t taps[] = {39, 120, 147, 174}, pitch[] = {64, 128, 192, 192};
constexpr uint32_t classes = 32, capacity = 192, maxSamples = 12288;
}  // namespace ilb
void warmLosslessD3d12();
void losslessGpu(const uint8_t* src, int width, int height, int bits, int nx, int ny, const SolveLossless& solve,
                   std::vector<uint32_t>& residuals);
void warmLosslessD3d11();
void releaseLosslessD3d();
decltype(losslessGpu) losslessD3d11;
decltype(losslessGpu) losslessAutoD3d;
#ifdef IPL_VK_BACKEND
decltype(losslessGpu) losslessVk;
void openLosslessVk(bool neural);
void closeLosslessVk();
#endif
