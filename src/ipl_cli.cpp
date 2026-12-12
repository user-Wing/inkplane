// Portable single-frame lossless frontend. All file paths come from wmain.
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <immintrin.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <zlib.h>
#include "ipl_input.hpp"
#include "lossless_gpu.hpp"
#include "mmax_gpu.hpp"

namespace {
using namespace std;
namespace fs = std::filesystem;
#include "lossless_standalone.inc"

void usage() {
  cout << "IPL  |  RGB / RGBA 16-bit lossless\n"
       << "  ipl [-p l1|l2|l3|mmax] [--device auto|cpu|d3d12|d3d11"
#ifdef IPL_VK_BACKEND
       << "|vulkan"
#endif
#ifdef INK_LINALG
       << "|d3d12-linalg"
#endif
       << "] [--adapter name] input.png [output.ipl]\n"
       << "  ipl image.png image.jxl ...\n"
       << "  ipl -d input.ipl [output.png]\n"
       << "Default: l1, auto, same folder. Existing files are never overwritten.\n";
}

V encode(IplImage image, int preset, const wstring& api) {
  using lossless::Backend;
  const int w = image.width, h = image.height;
  const bool neural = preset == 4;
  const bool supported = lossless::supportsGpu(w, h, 16, preset);
  if (api == L"auto" && supported) {
    for (const auto* candidate : {
#ifdef INK_LINALG
        L"d3d12-linalg",
#endif
#ifdef IPL_VK_BACKEND
        L"vulkan",
#endif
        L"d3d12", L"d3d11"}) {
      try {
        return encode(image, preset, candidate);
      } catch (const exception& e) {
        cerr << e.what() << ", trying next device\n";
        releaseLosslessD3d();
#ifdef IPL_VK_BACKEND
        closeLosslessVk();
#endif
      }
    }
  }
  const auto backend = api == L"auto" || api == L"cpu" ? Backend::CPU : Backend::GPU;
  const bool d11 = api == L"d3d11";
  auto gpu = d11 ? losslessD3d11 : losslessGpu;
  auto train = d11 ? trainMmax11 : trainMmax12;
  auto release = releaseLosslessD3d;
  if (backend == Backend::GPU && !supported)
    throw runtime_error("Forced GPU requires l1 or mmax and dimensions divisible by 4, 12x12 to 3840x2160");
#ifdef IPL_VK_BACKEND
  if (api == L"vulkan") {
    static HMODULE loader = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!loader) throw runtime_error("Vulkan runtime unavailable");
    openLosslessVk(neural);
    release = closeLosslessVk;
    gpu = losslessVk;
    train = trainMmaxVk;
  } else
#endif
  if (backend == Backend::GPU) {
    _wputenv_s(L"INK_D3D12_LINALG", api == L"d3d12-linalg" ? L"1" : L"0");
    if (d11) warmLosslessD3d11();
    else warmLosslessD3d12();
  }
  auto color = lossless::packBlocks(move(image.rgb), w, h, 16, preset, backend, release, gpu,
                                    neural && backend != Backend::CPU ? train : nullptr);
  return frameAlpha::pack(move(color), w, h, image.alpha);
}

// PNG always uses straight big-endian 16-bit samples. Sub-filter before DEFLATE.
V decodePng(const fs::path& path) {
  ifstream f(path, ios::binary | ios::ate);
  const auto size = f.tellg();
  if (size < 12 || size > 1000000000) throw runtime_error("Cannot open IPL or invalid file size");
  V packet(static_cast<size_t>(size));
  if (!f.seekg(0).read(reinterpret_cast<char*>(packet.data()), size)) throw runtime_error("Cannot read IPL");
  int w, h;
  auto a = frameAlpha::split(packet, w, h);
  if (!lossless::blockMagic(packet)) throw runtime_error("Expected a lossless IPL color stream");
  w = int(getLE(packet, 4, 2));
  h = int(getLE(packet, 6, 2));
  const bool ten = !frameAlpha::is(packet, "ILG1") && packet.at(8) == 10;
  V rgb = lossless::unpackBlocks(packet, 16);
  const int channels = a.empty() ? 3 : 4;
  V scan(size_t(h) * (1 + 2 * channels * w));
  auto* dest = scan.data();
  for (int y = 0; y < h; ++y) {
    *dest++ = 1;
    unsigned previous[4]{};
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      for (int c = 0; c < channels; ++c) {
        const int offset = c == 3 ? 2 * int(i) : 6 * int(i) + 2 * c;
        unsigned v = getLE(c == 3 ? a : rgb, offset, 2);
        if (ten && c != 3) v = (v * 65535 + 511) / 1023;
        *dest++ = uint8_t((v >> 8) - (previous[c] >> 8));
        *dest++ = uint8_t(v - previous[c]);
        previous[c] = v;
      }
    }
  }
  V out{137,80,78,71,13,10,26,10};
  auto big = [](V& b, uint32_t x) { putLE(b, _byteswap_ulong(x), 4); };
  auto chunk = [&](const char* type, const V& data) {
    big(out, uint32_t(data.size()));
    const size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    append(out, data);
    big(out, ::crc32(0, out.data() + start, uInt(data.size() + 4)));
  };
  V ihdr;
  big(ihdr, w);
  big(ihdr, h);
  ihdr.insert(ihdr.end(), {16, uint8_t(a.empty() ? 2 : 6), 0, 0, 0});
  chunk("IHDR", ihdr);
  uLongf n = compressBound(uLong(scan.size()));
  V compressed(n);
  ck(compress2(compressed.data(), &n, scan.data(), uLong(scan.size()), 1) == Z_OK);
  compressed.resize(n);
  chunk("IDAT", compressed);
  chunk("IEND", {});
  return out;
}

void writeNew(const fs::path& path, const V& bytes) {
  HANDLE f = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) throw runtime_error("Cannot create output (check permissions or existing file)");
  DWORD written = 0;
  bool ok = WriteFile(f, bytes.data(), DWORD(bytes.size()), &written, nullptr) && written == bytes.size();
  if (!CloseHandle(f) || !ok) {
    DeleteFileW(path.c_str());
    throw runtime_error("Incomplete output");
  }
}
}  // namespace

int wmain(int argc, wchar_t** argv) try {
  if (argc == 1) { usage(); return 0; }
  int preset = 1;
  bool decode = false;
  wstring api = L"auto", adapter;
  vector<fs::path> files;
  for (int i = 1; i < argc; ++i) {
    wstring arg = argv[i];
    auto value = [&]() -> wstring {
      if (++i == argc) throw runtime_error("Missing option value");
      return argv[i];
    };
    if (arg == L"--help" || arg == L"-h") { usage(); return 0; }
    if (arg == L"--preset" || arg == L"-p") {
      auto p = value();
      preset = p == L"mmax" ? 4 : p == L"l1" ? 1 : p == L"l2" ? 2 : p == L"l3" ? 3 : 0;
      if (!preset) throw runtime_error("Expected l1, l2, l3 or mmax");
    } else if (arg == L"--backend" || arg == L"--device") api = value();
    else if (arg == L"--adapter") adapter = value();
    else if (arg == L"-d" || arg == L"--decode") decode = true;
    else if (!arg.empty() && arg[0] == L'-') throw runtime_error("Unknown option");
    else files.emplace_back(arg);
  }
  if (files.empty()) throw runtime_error("Missing input image");
  if (api == L"linalg") api = L"d3d12-linalg";
  if (api != L"auto" && api != L"cpu" && api != L"d3d12" && api != L"d3d11"
#ifdef IPL_VK_BACKEND
      && api != L"vulkan"
#endif
#ifdef INK_LINALG
      && api != L"d3d12-linalg"
#endif
  ) throw runtime_error("Unsupported backend in this build");
  if (!adapter.empty() && (api == L"cpu" || preset == 2 || preset == 3))
    throw runtime_error("Adapter requires a GPU preset");
  if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) throw runtime_error("COM initialization failed");
  _wputenv_s(L"INK_GPU_ADAPTER", adapter.c_str());
  const bool explicitOutput = files.size() == 2 &&
      !_wcsicmp(files[1].extension().c_str(), decode ? L".png" : L".ipl");
  const auto output = explicitOutput ? files.back() : fs::path();
  if (explicitOutput) files.pop_back();
  int errors = 0;
  for (const auto& file : files) {
    try {
      fs::path dest = output.empty() ? fs::path(file).replace_extension(decode ? L".decoded.png" : L".ipl") : output;
      if (fs::exists(dest)) throw runtime_error("Output already exists");
      V bytes = decode ? decodePng(file) : encode(readImage(file.c_str()), preset, api);
      writeNew(dest, bytes);
      cout << dest.u8string() << "  " << bytes.size() << " bytes\n";
    } catch (const exception& e) {
      cerr << file.u8string() << ": " << e.what() << '\n';
      ++errors;
    }
  }
  CoUninitialize();
  return errors ? 1 : 0;
} catch (const exception& e) {
  cerr << e.what() << '\n';
  return 1;
}
