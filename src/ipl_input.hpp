#pragma once
#include <cstdint>
#include <vector>
#include <array>
#include <memory>
#include <future>

struct JpegPlane {
  std::array<uint16_t, 64> quant{};
  std::vector<const int16_t*> rows;
};

struct IplImage {
  int width = 0, height = 0, bits = 16;
  std::vector<uint8_t> rgb, alpha;  // Unscaled RGB samples in uint16 LE and optional straight A16LE.
  int sx = 0, sy = 0;  // Nonzero for JPEG prediction, with packed RGB8 reference.
  JpegPlane jpeg[3];
  std::shared_ptr<void> jpegOwner;  // Keeps libjpeg's coefficient rows alive.
  std::shared_future<void> jpegReady;
};

IplImage readJpeg(std::vector<uint8_t> bytes);
IplImage readImage(const wchar_t* path);
