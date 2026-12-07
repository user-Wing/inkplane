#pragma once

#include "inverse_avx512.hpp"
#include <intrin.h>

static bool residualAvx512() {
  static const bool enabled = [] {
    const char* requested = std::getenv("INKPLANE_SIMD");
    if (requested && std::strcmp(requested, "avx2") == 0) return false;
    int flags[4]{};
    __cpuid(flags, 0);
    if (flags[0] >= 7) {
      __cpuid(flags, 1);
      // The OS must enable XMM, YMM, opmask and both parts of the ZMM state.
      if ((flags[2] & (1 << 27)) && (_xgetbv(0) & 0xe6u) == 0xe6u) {
        __cpuidex(flags, 7, 0);
        // MSVC /arch:AVX512 may emit F, DQ, CD, BW and VL instructions.
        constexpr uint32_t required = 0xd0030000u;
        if ((uint32_t(flags[1]) & required) == required) return true;
      }
    }
    if (requested && std::strcmp(requested, "avx512") == 0)
      throw std::runtime_error("AVX-512 is unavailable on this CPU or OS");
    return false;
  }();
  return enabled;
}
