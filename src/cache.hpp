#pragma once

constexpr int gpuStepOptions = 13;
struct GpuStepSeed {
  int32_t weight, u, z, slope, span;
  uint32_t levels[2 * gpuStepOptions];
};
static_assert(sizeof(GpuStepSeed) == (5 + 2 * gpuStepOptions) * 4);

static int gpuSizeIndex(int side) {
  return side == 4 ? 0 : side == 8 ? 1 : side == 16 ? 2 : 3;
}

struct GpuPlane {
  struct Grid {
    int cols = 0, rows = 0;
    const GpuStepSeed* steps = nullptr;
    const int32_t* dct = nullptr;

    size_t block(int x, int y, int bw, int bh) const {
      return size_t(y / bh) * cols + x / bw;
    }
    bool contains(int x, int y, int bw, int bh) const {
      return x >= 0 && y >= 0 && x % bw == 0 && y % bh == 0 && x / bw < cols && y / bh < rows;
    }
  };
  int families = 0;
  int width = 0, height = 0;
  const uint32_t* prefix = nullptr;
  std::array<Grid, 16> shapes;

  const Grid& grid(int bw, int bh) const {
    return shapes[4 * gpuSizeIndex(bw) + gpuSizeIndex(bh)];
  }
  const GpuStepSeed* stepAt(int x, int y, int bw, int bh) const {
    const auto& g = grid(bw, bh);
    return g.steps && g.contains(x, y, bw, bh) ? g.steps + g.block(x, y, bw, bh) * 4 * families : nullptr;
  }
  const int32_t* dctAt(int x, int y, int bw, int bh) const {
    const auto& g = grid(bw, bh);
    return g.dct && g.contains(x, y, bw, bh) ? g.dct + g.block(x, y, bw, bh) * bw * bh : nullptr;
  }
  int stripeSum(int axis, int u, int start, int count, int skip) const {
    const auto p = [&](int v) {
      const auto packed = prefix[size_t(axis) * width * height + (axis ? size_t(u) * width + v : size_t(v) * width + u)];
      return int(skip == 2 ? packed >> 16 : packed & 0xffffu);
    };
    return p(start + (count - 1) * skip) - (start % 16 >= skip ? p(start - skip) : 0);
  }
};

struct GpuTimes {
  double upload = 0, step = 0, transform = 0, prefix = 0, readback = 0;
  size_t stepRecords = 0, dctBlocks = 0, readBytes = 0;
};

