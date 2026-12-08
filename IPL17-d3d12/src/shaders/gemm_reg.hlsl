// D3D12 FP32 GEMM with register blocking: C[M,N] = A[M,K] * B[K,N].
// B is stored as weights[N,K] (row-major, i.e. B^T), matching conv weight layout.
//
// Tile: 64x64 outputs per group of 16x16 threads; each thread owns a 4x4 block.
// K blocked by 16. A is staged as [m][k], B as [k][n] (transposed while loading).
// fp32 accumulates in registers, so the FMA:load ratio is 16 per k-step per thread.
Buffer<float> g_a : register(t0);
Buffer<float> g_b : register(t1);
RWBuffer<float> g_c : register(u0);
cbuffer Dims : register(b0) {
  uint g_m;
  uint g_n;
  uint g_k;
  uint g_pad;
};

#define TILE 64
#define TK 16

groupshared float s_a[TILE][TK + 1];  // reused per K block: [64 m][16 k]
groupshared float s_b[TK][TILE + 1];  // [16 k][64 n]

[numthreads(16, 16, 1)]
void gemm_reg4(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint m0 = gid.y * TILE;
  const uint n0 = gid.x * TILE;

  float acc[4][4];
  [unroll]
  for (int i = 0; i < 4; ++i)
    [unroll]
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

  for (uint kb = 0; kb < g_k; kb += TK) {
    // Each of the 256 threads stages 4 A elements and 4 B elements (64*16/256 = 4 each).
    [unroll]
    for (uint s = 0; s < 4; ++s) {
      const uint flat = (ty * 16 + tx) + s * 256;       // 0..1023 over the 64x16 A tile
      const uint r = flat / TK;                          // m offset 0..63
      const uint c = flat % TK;                          // k offset 0..15
      const uint gm = m0 + r;
      const uint gk = kb + c;
      s_a[r][c] = (gm < g_m && gk < g_k) ? g_a[gm * g_k + gk] : 0.0f;
    }
    [unroll]
    for (uint s2 = 0; s2 < 4; ++s2) {
      const uint flat = (ty * 16 + tx) + s2 * 256;       // 0..1023 over the 16x64 B tile
      const uint krow = flat / TILE;                     // k offset 0..15
      const uint cn = flat % TILE;                       // n offset 0..63
      const uint gn = n0 + cn;
      const uint gk = kb + krow;
      // g_b is [n][k]; we need s_b[k][n] so the inner product indexes cleanly.
      s_b[krow][cn] = (gn < g_n && gk < g_k) ? g_b[gn * g_k + gk] : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    // 4x4 register block: thread (tx,ty) covers rows m0+ty*4..+3 and cols n0+tx*4..+3.
    const uint lr = ty * 4;
    const uint lc = tx * 4;
    [unroll]
    for (uint kk = 0; kk < TK; ++kk) {
      float av[4], bv[4];
      [unroll]
      for (int i = 0; i < 4; ++i) av[i] = s_a[lr + i][kk];
      [unroll]
      for (int j = 0; j < 4; ++j) bv[j] = s_b[kk][lc + j];
      [unroll]
      for (int i = 0; i < 4; ++i)
        [unroll]
        for (int j = 0; j < 4; ++j) acc[i][j] = mad(av[i], bv[j], acc[i][j]);
    }
    GroupMemoryBarrierWithGroupSync();
  }

  [unroll]
  for (int i = 0; i < 4; ++i) {
    const uint gm = m0 + ty * 4 + i;
    if (gm >= g_m) continue;
    [unroll]
    for (int j = 0; j < 4; ++j) {
      const uint gn = n0 + tx * 4 + j;
      if (gn < g_n) g_c[gm * g_n + gn] = acc[i][j];
    }
  }
}
