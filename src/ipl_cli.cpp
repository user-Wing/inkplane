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
  cout << "IPL  |  RGB / RGBA 8/10/16-bit lossless\n"
       << "  ipl [-p l1|l2|l3|mmax] [--backend auto|cpu|d3d12|d3d11"
#ifdef IPL_VK_BACKEND
       << "|vulkan"
#endif
#ifdef INK_LINALG
       << "|linalg|d3d12-linalg"
#endif
       << "] [--adapter name] input.png [output.ipl]\n"
#ifdef IPL_JPEG
       << "  ipl image.jpg image.png image.jxl ...\n"
#else
       << "  ipl image.png image.jxl ...\n"
#endif
       << "  --device is an alias for --backend.\n"
       << "  ipl -d input.ipl [output.png]\n"
       << "Default: l1, auto, same folder. Existing files are never overwritten.\n";
}

V encode(IplImage& image, int preset, const wstring& api) {
  using lossless::Backend;
  const int w = image.width, h = image.height;
  const bool neural = preset == 4;
  const auto backend = api == L"cpu" ? Backend::CPU : Backend::GPU;
  const bool d11 = api == L"d3d11";
  auto gpu = d11 ? losslessD3d11 : losslessGpu;
  auto train = d11 ? trainMmax11 : trainMmax12;
  auto release = releaseLosslessD3d;
  if (backend == Backend::GPU && !lossless::supportsGpu(w, h, image.bits, preset))
    throw runtime_error("Forced GPU requires l1 or mmax, 1x1 through 3840x2160");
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
  auto color = lossless::packBlocks(move(image.rgb), w, h, image.bits, preset, backend, release, gpu,
                                    neural && backend != Backend::CPU ? train : nullptr);
  return frameAlpha::pack(move(color), w, h, image.alpha);
}

#include "ipl_tiles.inc"

V encodeFile(const fs::path& path, int preset, const wstring& api, size_t& nextDevice) {
  auto image = readImage(path.c_str());
  if (image.sx && (preset == 1 || preset == 4) && lossless::jpeg::canMix(image.width, image.height)) {
    auto best = encodeTiles(image, 1, api, true);
    if (preset == 4) {
      auto mixed = encodeTiles(image, preset, api, true);
      if (mixed.size() < best.size()) best.swap(mixed);
    }
    return best;
  }
  if (image.sx || image.width > 65535 || image.height > 65535 || int64_t(image.width)*image.height > 50000000)
    return encodeTiles(image, preset, api);
  if (api != L"auto") return encode(image, preset, api);
  if (lossless::supportsGpu(image.width, image.height, image.bits, preset)) {
    static constexpr const wchar_t* devices[] = {
#ifdef INK_LINALG
      L"d3d12-linalg",
#endif
#ifdef IPL_VK_BACKEND
      L"vulkan",
#endif
      L"d3d12", L"d3d11"};
    while (nextDevice < size(devices)) {
      try {
        return encode(image, preset, devices[nextDevice]);
      } catch (const exception& e) {
        cerr << e.what() << ", trying next device for this batch\n";
        ++nextDevice;
        releaseLosslessD3d();
#ifdef IPL_VK_BACKEND
        closeLosslessVk();
#endif
      }
      if (image.rgb.empty()) image = readImage(path.c_str());
    }
  }
  return encode(image, preset, L"cpu");
}

// PNG uses one depth for all channels. Keep full precision for mixed-depth alpha.
V decodePng(const fs::path& path) {
  ifstream f(path, ios::binary | ios::ate);
  const auto size = f.tellg();
  if (size < 12) throw runtime_error("Cannot open IPL or invalid file size");
  V packet(static_cast<size_t>(size));
  if (!f.seekg(0).read(reinterpret_cast<char*>(packet.data()), size)) throw runtime_error("Cannot read IPL");
  auto image = decodeTiles(packet);
  int w = image.width, h = image.height, bits = image.bits;
  auto& a = image.alpha;
  auto& rgb = image.rgb;
  bool png8 = bits == 8;
  for (size_t i = 0; png8 && i < a.size(); i += 2) png8 = a[i] == a[i + 1];
  const int channels = a.empty() ? 3 : 4;
  V scan(1 + (png8 ? 1 : 2) * channels * w);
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
  ihdr.insert(ihdr.end(), {uint8_t(png8 ? 8 : 16), uint8_t(a.empty() ? 2 : 6), 0, 0, 0});
  chunk("IHDR", ihdr);
  z_stream stream{};
  ck(deflateInit(&stream, 1) == Z_OK);
  struct End {
    z_stream& stream;
    ~End() { deflateEnd(&stream); }
  } cleanup{stream};
  V compressed(1 << 20);
  stream.next_out = compressed.data();
  stream.avail_out = uInt(compressed.size());
  for (int y = 0; y < h; ++y) {
    auto* dest = scan.data();
    *dest++ = 1;
    unsigned previous[4]{};
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      for (int c = 0; c < channels; ++c) {
        const size_t offset = c == 3 ? 2 * i : 6 * i + 2 * c;
        unsigned v = getLE(c == 3 ? a : rgb, offset, 2);
        if (bits == 10 && c != 3) v = (v * 65535 + 511) / 1023;
        if (bits == 8 && c != 3 && !png8) v *= 257;
        if (!png8) *dest++ = uint8_t((v >> 8) - (previous[c] >> 8));
        *dest++ = uint8_t(v - previous[c]);
        previous[c] = v;
      }
    }
    stream.next_in = scan.data();
    stream.avail_in = uInt(scan.size());
    const bool last = y + 1 == h;
    do {
      const int status = deflate(&stream, last ? Z_FINISH : Z_NO_FLUSH);
      ck(status == Z_OK || status == Z_STREAM_END);
      if (!stream.avail_out || status == Z_STREAM_END) {
        compressed.resize(compressed.size() - stream.avail_out);
        if (!compressed.empty()) chunk("IDAT", compressed);
        if (status == Z_STREAM_END) break;
        stream.next_out = compressed.data();
        stream.avail_out = uInt(compressed.size());
      }
    } while (stream.avail_in || last);
  }
  chunk("IEND", {});
  return out;
}

void writeNew(const fs::path& path, const V& bytes) {
  HANDLE f = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) throw runtime_error("Cannot create output (check permissions or existing file)");
  bool ok = true;
  for (size_t pos = 0; ok && pos < bytes.size();) {
    DWORD written = 0, count = DWORD(min<size_t>(bytes.size() - pos, 1 << 26));
    ok = WriteFile(f, bytes.data() + pos, count, &written, nullptr) && written == count;
    pos += written;
  }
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
  if (api == L"d3d12-linalg" && files.size() > 1) api = L"auto";
  size_t nextDevice = 0;
  int errors = 0;
  for (const auto& file : files) {
    try {
      fs::path dest = output.empty() ? fs::path(file).replace_extension(decode ? L".decoded.png" : L".ipl") : output;
      if (fs::exists(dest)) throw runtime_error("Output already exists");
      V bytes = decode ? decodePng(file) : encodeFile(file, preset, api, nextDevice);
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
