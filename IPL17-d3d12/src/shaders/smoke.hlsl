// Separable 5-tap vertical box average, integer domain.
// Each thread produces one output uint (two uint16 pixels), so there is no write conflict
// and no atomics: the shape every IPL17 stage takes (planes in, planes out, integer math).
Buffer<uint> g_in : register(t0);
RWBuffer<uint> g_out : register(u0);
cbuffer Consts : register(b0) {
  uint g_w;      // width in uint16 samples (even)
  uint g_words;  // width in uint words = g_w / 2
  uint g_h;
  uint g_pad;
};

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static uint sample_at(uint x, uint y) {
  const uint idx = y * g_words + (x >> 1);
  const uint packed = g_in[idx];
  return (x & 1u) ? (packed >> 16) : (packed & 0xffffu);
}

[numthreads(16, 16, 1)]
void filter_vertical(uint3 tid : SV_DispatchThreadID) {
  const uint wx = tid.x;  // output word index
  const uint y = tid.y;
  if (wx >= g_words || y >= g_h) return;
  uint out_word = 0;
  [unroll]
  for (uint half = 0; half < 2; ++half) {
    const uint x = wx * 2u + half;
    int acc = 0;
    [unroll]
    for (int k = -2; k <= 2; ++k) {
      const uint yy = (uint)clampi((int)y + k, 0, (int)g_h - 1);
      acc += (int)sample_at(x, yy);
    }
    const uint v = (uint)((acc + 2) / 5) & 0xffffu;
    out_word |= v << (half * 16u);
  }
  g_out[y * g_words + wx] = out_word;
}
