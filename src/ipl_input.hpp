#pragma once
#include <cstdint>
#include <vector>

struct IplImage {
  int width = 0, height = 0;
  std::vector<uint8_t> rgb, alpha;  // RGB48LE and optional straight A16LE.
};

IplImage readImage(const wchar_t* path);
