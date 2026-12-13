// Native single-plane IPC1. The caller owns color, subsampling and tiling.
#include <zlib.h>

#define main ipc1_plane_main
#include "ipc1.cpp"
#undef main

namespace {
constexpr int flags = 31493, qm = 2, tools = 111;

int quantizer(int w, int h, int d, int q) {
  ck(w >= 1 && w <= 3840 && h >= 1 && h <= 2160);
  ck(d >= 8 && d <= 16 && d % 2 == 0 && q >= 1 && q <= 512);
  return max(1, (q * (1 << d) + 512) / 1024);
}

void save(const wchar_t* path, const V& bytes) {
  ofstream f(path, ios::binary);
  f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  f.close();
  ck(f.good());
}

string analyze(const wstring& requested, const V& samples, Activity& a) {
  // The shared activity shaders have three dispatch slots. Unused slots
  // read just the first sample and write to their own unused cells.
  const uint32_t count = a.planes[1].cell;
  a.planes[1] = {1, 1, 0, count};
  a.planes[2] = {1, 1, 0, count+1};
  a.data.resize(count+2);
  const bool automatic = requested == L"auto" || requested == L"auto-vulkan";
  for (string name : {"d3d12-linalg", "vulkan", "d3d12", "d3d11", "cpu"}) {
    if (requested == L"auto-vulkan" && name == "d3d12-linalg") continue;
    if (!automatic && requested != wstring(name.begin(), name.end())) continue;
    try {
      if (name == "cpu") analyzeCpu(samples.data(), a);
      else if (name == "vulkan") {
#ifdef IPL_VK_BACKEND
        analyzeVk(samples.data(), samples.size(), a);
#else
        throw runtime_error("Vulkan unavailable in this build");
#endif
      } else {
        _putenv_s("INK_D3D12_LINALG", name == "d3d12-linalg" ? "1" : "0");
        analyzeD3d(name == "d3d11" ? name : "d3d12", samples.data(), samples.size(), a);
      }
      return name;
    } catch (const exception&) {
      if (!automatic || name == "cpu") throw;
    }
  }
  throw invalid_argument("Unknown device");
}

void encode(wchar_t** av) {
  int w = stoi(av[2]), h = stoi(av[3]), d = stoi(av[4]);
  int q = quantizer(w, h, d, stoi(av[5]));
  const wstring preset = av[6];
  ck(preset == L"p1-gs" || preset == L"p2");
  V raw(size_t(w) * h * (d == 8 ? 1 : 2));
  ifstream f(av[8], ios::binary);
  f.read(reinterpret_cast<char*>(raw.data()), raw.size());
  ck(f.good() && f.peek() == EOF);

  Pic p(w, h, d, q, flags, qm, true, {}, tools);
  p.input(raw);
  // Activity reads full-range little-endian words at the original resolution.
  if (d == 8) {
    raw.resize(raw.size() * 2);
    for (int i = w*h-1; i >= 0; --i) {
      raw[2*i] = raw[i];
      raw[2*i+1] = 0;
    }
  }
  Activity activity(w, h);
  string device = analyze(av[7], raw, activity);
  int cols = (w+7)/8;
  p.activity = {activity.data.data(), cols, cols, (h+7)/8};
  p.preset = preset == L"p1-gs" ? 1 : 2;
  p.rd = p.partRd = p.pixelRdoq = p.residualSearch = true;
  p.fastPartition = p.preset == 2;
  p.quantSearch = p.preset;
  p.run();
  save(av[9], wrap(p, nullptr, p.flags, p.io.b));
  cout << "{\"device\":\"" << device << "\"}\n";
}

void decode(const wchar_t* input, const wchar_t* output) {
  ifstream f(input, ios::binary | ios::ate);
  const streamoff length = f.tellg();
  ck(length >= HDR_V3 + 4);
  V b(HDR_V3);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(b.data()), b.size());
  ck(f.good() && !memcmp(b.data(), MAGIC, 4) && b[4] == 3);
  const int w = getLE(b, 9, 2), h = getLE(b, 11, 2);
  const int q = getLE(b, 13, 2);
  ck(q >= 1 && q <= quantizer(w, h, b[5], 512));
  // IPC1 repeats border samples to fill its 64x64 coding units.
  ck(length == HDR_V3 + getLE(b, 15, 4) &&
     length <= HDR_V3 + 8 * ((w+63)/64*64) * ((h+63)/64*64));
  b.resize(size_t(length));
  f.read(reinterpret_cast<char*>(b.data()+HDR_V3), length-HDR_V3);
  ck(f.good());
  const Header hdr = readHeader(b);
  ck(!hdr.tagged && hdr.f == flags && hdr.qm == qm && hdr.tools == tools);
  Pic p(w, h, hdr.d, hdr.q, flags, qm, false, V(b.begin()+HDR_V3, b.end()), tools);
  p.run();
  save(output, p.pixels());
}
}

int wmain(int argc, wchar_t** argv) {
  try {
    if (argc == 10 && wstring(argv[1]) == L"enc") encode(argv);
    else if (argc == 4 && wstring(argv[1]) == L"dec") decode(argv[2], argv[3]);
    else throw invalid_argument("Usage: ipl-plane enc W H bits Q preset device input.raw output.ipc | dec input.ipc output.raw");
    return 0;
  } catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
  }
}
