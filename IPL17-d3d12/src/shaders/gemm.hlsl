// D3D12 FP32 GEMM: the single primitive the whole neural codec runs on.
//
// Layout: C[M,N] = A[M,K] * B[K,N], all row-major float32, where B is the *pre-transposed*
// weight matrix (own W[N,K], so B = W^T is the standard "weights are [out][in]" convention
// used by every conv kernel in this project).
//
// Kernel: 16x16 output tile, one thread per output element, K loop fully unrolled by 4.
// This is deliberately simple (no shared-memory tiling of A/B yet) because the first
// question is whether the 780M's FP32 units are usable at all from D3D12 — the second
// measurement will add groupshared tiling.
Buffer<float> g_a : register(t0);    // activations, M x K
Buffer<float> g_b : register(t1);    // weights,     N x K (row-major, i.e. B^T)
RWBuffer<float> g_c : register(u0);  // output,      M x N
cbuffer Dims : register(b0) {
  uint g_m;
  uint g_n;
  uint g_k;
  uint g_pad;
};

groupshared float tile_a[16][17];
groupshared float tile_b[16][17];

[numthreads(16, 16, 1)]
void gemm_naive(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint row = gid.y * 16 + tid.y;
  const uint col = gid.x * 16 + tid.x;
  if (row >= g_m || col >= g_n) return;
  float acc = 0.0f;
  for (uint k = 0; k < g_k; ++k) {
    acc += g_a[row * g_k + k] * g_b[col * g_k + k];
  }
  g_c[row * g_n + col] = acc;
}

// Tiled variant: one 16x16 output tile per group, both operands staged through groupshared.
// Each of the 16x16 threads loads one element of A and one of B per K-step, then all
// threads accumulate over the tile. This is the shape the conv layers will use.
[numthreads(16, 16, 1)]
void gemm_tiled(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint row0 = gid.y * 16;
  const uint col0 = gid.x * 16;
  float acc = 0.0f;
  for (uint kb = 0; kb < g_k; kb += 16) {
    // stage A tile: rows of A (row0..row0+15), k in kb..kb+15
    {
      const uint r = row0 + ty;
      const uint k = kb + tx;
      tile_a[ty][tx] = (r < g_m && k < g_k) ? g_a[r * g_k + k] : 0.0f;
    }
    // stage B tile: B is (N x K) row-major, so B^T[k][n]; we need Bt[k][col]
    {
      const uint r = col0 + ty;   // this is the N index
      const uint k = kb + tx;
      tile_b[tx][ty] = (r < g_n && k < g_k) ? g_b[r * g_k + k] : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint kk = 0; kk < 16; ++kk) {
      acc += tile_a[ty][kk] * tile_b[kk][tx];
    }
    GroupMemoryBarrierWithGroupSync();
  }
  const uint row = row0 + ty;
  const uint col = col0 + tx;
  if (row < g_m && col < g_n) g_c[row * g_n + col] = acc;
}
