#pragma once
#include <cstdint>
#include <vector>

struct IplImage {
  int width = 0, height = 0, bits = 16;
  std::vector<uint8_t> rgb, alpha;  // Unscaled RGB samples in uint16 LE and optional straight A16LE.
};

IplImage readImage(const wchar_t* path);
