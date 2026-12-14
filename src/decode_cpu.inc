// x64 baseline build. Only enter wide kernels when the OS saves their full state.
namespace cpu {
enum Width { scalar, sse2, avx2, avx512 };
struct Capabilities {
  Width width, dot;
  bool crc, neural;
};
Capabilities detect() {
  int a[4];
  __cpuid(a, 0);
  int leaves = a[0];
  bool amd = a[1]==0x68747541 && a[3]==0x69746e65 && a[2]==0x444d4163;
  __cpuidex(a, 1, 0);
  unsigned f = a[2];
  bool zen4 = amd && (a[0]&0x0fff0f00)==0x00a60f00;
  Width supported = (a[3] & (1<<26)) ? sse2 : scalar;
  auto state = (f & 0x18000000) == 0x18000000 ? _xgetbv(0) : 0;
  __cpuid(a,0x80000000);
  bool lzcnt=false;
  if (unsigned(a[0])>=0x80000001u) {
    __cpuid(a,0x80000001);
    lzcnt=(a[2]&32)!=0;
  }
  if (lzcnt && leaves >= 7 && (state & 6) == 6) {
    __cpuidex(a, 7, 0);
    if (a[1] & 32) {
      supported = avx2;
      if ((state & 0xe6) == 0xe6 && (a[1] & 0xc0030000u) == 0xc0030000u &&
          (a[1] & (1<<28))) supported = avx512;
    }
  }
  // On Zen 4 the two 256-bit gathers beat the 512-bit gather/scatter pair.
  Width chosen = zen4 && supported==avx512 ? avx2 : supported;
  const char* force = getenv("IPL_SIMD");
  if (force && strcmp(force,"auto")) {
    const char* names[]{"scalar","sse2","avx2","avx512"};
    int i = 0;
    while (i <= supported && strcmp(names[i],force)) ++i;
    if (i > supported) throw runtime_error("Unsupported IPL_SIMD selection");
    chosen = Width(i);
  }
  return {chosen, !force || !strcmp(force,"auto") ? supported : chosen, chosen >= avx2 && (f & (1<<20)) != 0,
          chosen >= avx2 && (f & 0x20001000) == 0x20001000};
}
const Capabilities& caps() {
  static const auto c = detect();
  return c;
}
uint32_t portableCrc(const uint8_t* data, size_t size) {
  static const auto table = [] {
    array<uint32_t,256> t{};
    for (unsigned i=0;i<256;++i) {
      unsigned v=i;
      for(int j=0;j<8;++j) v=(v>>1)^((0u-(v&1))&0x82f63b78u);
      t[i]=v;
    }
    return t;
  }();
  unsigned crc=~0u;
  for(size_t i=0;i<size;++i) crc=(crc>>8)^table[(crc^data[i])&255];
  return ~crc;
}
}
