#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

// Native 420 planes share the input buffer. Offsets are in samples, including
// when the first chroma sample is in the upper half of a GPU input word.
struct PlaneLayout {
  uint32_t width, height, sample, cell;
  uint32_t cols() const { return (width + 7) / 8; }
  uint32_t rows() const { return (height + 7) / 8; }
};

struct Cell {
  uint32_t bounds;  // minimum and maximum in low/high halfwords
  uint32_t detail;  // mean high-pass magnitude and AA line gain
};
static_assert(sizeof(Cell) == 8);

struct SourceStats {
  int low = 65535, high = 0, noise = 0, line = 0;
};

struct FineLine {
  uint32_t geometry, levels;
  int intercept() const { return int(geometry & 511) - 128; }
  int slope() const { return int((geometry >> 9) & 31) - 8; }
  int span() const { return (geometry >> 14) & 255; }
  int axis() const { return geometry >> 22; }
};
static_assert(sizeof(FineLine) == 8);

// Keep the best geometry intact. The second geometry spans two 12-bit fields
// between the two 20-bit level pairs, matching fine.hlsl.
struct FinePair {
  uint32_t geometry, levelsAndLow, highAndLevels;
  FineLine line(bool second) const {
    if (!second) return {geometry, levelsAndLow & 0xfffffu};
    return {(levelsAndLow >> 20) | ((highAndLevels & 0xfffu) << 12), highAndLevels >> 12};
  }
};
static_assert(sizeof(FinePair) == 12);

struct FineGrid { uint32_t bw, bh, cols, rows, first; };

struct Activity {
  std::array<PlaneLayout, 3> planes;
  std::vector<Cell> data;
  std::array<uint32_t,3> rasterWord;
  uint32_t endWord;
  std::array<std::array<FineGrid,6>,3> grids{};
  std::array<int,3> planeQ{};
  std::vector<FinePair> fine;
  bool keepLuma = false;
  std::vector<FineLine> first;
  bool singleLine = false;
  size_t lineBytes() const { return first.size()*sizeof(FineLine)+fine.size()*sizeof(FinePair); }
  size_t recordBytes() const { return singleLine ? sizeof(FineLine) : sizeof(FinePair); }
  bool rankIntra = false;
  explicit Activity(int w, int h) {
    uint32_t sample = 0, cell = 0;
    for (int i=0; i<3; ++i) {
      auto& p = planes[i];
      p = {uint32_t(i ? (w+1)/2 : w), uint32_t(i ? (h+1)/2 : h), sample, cell};
      sample += p.width * p.height;
      cell += p.cols() * p.rows();
    }
    data.resize(cell);
    endWord = cell * 2;
    for (int i=0; i<3; ++i) {
      rasterWord[i] = endWord;
      endWord += ((planes[i].width+1)/2)*planes[i].height;
    }
  }
  void prepareFine(const std::array<int,3>& quantizers, bool squaresOnly=false) {
    planeQ = quantizers;
    uint32_t records = 0;
    for (int i=0; i<3; ++i) {
      auto p = planes[i];
      int index = 0;
      for (uint32_t side : {8u,16u}) for (int shape=0; shape<3; ++shape) {
        uint32_t bw = shape==1 ? side/2 : side, bh = shape==2 ? side/2 : side;
        auto& g = grids[i][index++];
        if (squaresOnly && shape) { g = {}; continue; }
        g = {bw,bh,p.width/bw,p.height/bh,records};
        records += g.cols*g.rows;
      }
    }
    fine.resize(singleLine ? 0 : records);
    first.resize(singleLine ? records : 0);
  }
  FineLine lineAt(int i, int x, int y, int bw, int bh, bool second=false) const {
    const auto& g = grids[i][3*(std::max(bw,bh)==16) + (bw==bh ? 0 : bw<bh ? 1 : 2)];
    const size_t index=g.first+(y/bh)*g.cols+x/bw;
    return singleLine ? first[index] : fine[index].line(second);
  }
  size_t fineOffset(bool rgb) const { return rgb ? endWord*size_t(4) : data.size()*sizeof(Cell); }
  size_t readBytes(bool rgb) const { return fineOffset(rgb) + lineBytes(); }
  std::array<uint32_t,4> fitConstants(int i, const FineGrid& g, bool rgb) const {
    return {g.bw, g.bh, uint32_t(fineOffset(rgb) + g.first*recordBytes()), uint32_t(planeQ[i]) | (singleLine ? 65536u : 0u)};
  }
  std::array<uint32_t,8> constants(int i,bool rgb) const {
    const auto& p = planes[i];
    return {p.width,p.height,p.sample,p.cell,planes[0].width,planes[0].height,rasterWord[i],uint32_t(rgb)};
  }
  void unpack(const void* readback, uint8_t* native);
};

struct ActivityView {
  const Cell* cells = nullptr;
  int stride = 0, cols = 0, rows = 0;
  bool ranked = false;
  SourceStats block(int x, int y, int w, int h) const {
    SourceStats s;
    // Pic pads to multiples of 64 by repeating the last visible sample.
    int y1 = std::min((y + h - 1) / 8, rows - 1);
    int x1 = std::min((x + w - 1) / 8, cols - 1);
    for (int j = std::min(y / 8, y1); j <= y1; ++j)
      for (int i = std::min(x / 8, x1); i <= x1; ++i) {
        const Cell c = cells[j * stride + i];
        s.low = std::min(s.low, int(c.bounds & 65535));
        s.high = std::max(s.high, int(c.bounds >> 16));
        const unsigned mask=ranked ? 1023u : 65535u;
        s.noise = std::max(s.noise, int(c.detail & mask));
        s.line = std::max(s.line, int((c.detail >> 16) & mask));
      }
    return s;
  }
};

using FrameClock = std::chrono::steady_clock;
static inline double msSince(FrameClock::time_point t) {
  return std::chrono::duration<double, std::milli>(FrameClock::now() - t).count();
}
struct FrontTimes {
  std::string device = "CPU";
  uint64_t sourceId = 0;
  size_t fitUploadBytes = 0, fitReadBytes = 0;
  double fitPack = 0, orientedGpu = 0, orientedWait = 0;
  double intraMatrix = 0;
  double init = 0, upload = 0, kernel = 0, fit = 0, read = 0;
  double submit = 0, wait = 0, unpack = 0, copyIn = 0, copyOut = 0;
  double queueWait = 0, coefficients = 0, color = 0, horizontal = 0, vertical = 0;
};
struct RgbViewport {
  uint32_t w, h, contentW, contentH;
  bool alpha;
  const uint32_t* correction;
};
void analyzeCpu(const uint8_t* source, Activity& out);
#ifdef IPL_VK_BACKEND
FrontTimes analyzeVk(const uint8_t* source, size_t bytes, Activity& out);
#endif
void splitRgb(const uint8_t* rgba, int w, int h, uint8_t* native);
FrontTimes analyzeD3d(const std::string& backend, const uint8_t* source, size_t bytes, Activity& out, uint8_t* native = nullptr,
                      const RgbViewport* viewport = nullptr);
void warmD3d(const std::string& backend);
void releaseD3d();
using OrientedSums = int64_t[32][33];
bool orientedSums12(FrontTimes& times, const uint8_t* recon, int w, int h, int weight, OrientedSums& sums);
double processCpuMs();
void quantizeDct10(const int* sums, const int* steps, int* levels, int count, bool wide);
void quantizeDct512(const int* sums, const int* steps, int* levels, int count);
