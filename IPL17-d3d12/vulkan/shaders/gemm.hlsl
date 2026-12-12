// FP32 GEMM -- ONE source shared by the D3D12 (fxc -> DXBC) and the Vulkan (dxc -> SPIR-V)
// builds, so the two backends provably run the same arithmetic.
//
// The math body is a VERBATIM copy of IPL17-d3d12/src/shaders/gemm.hlsl. Only the
// resource declarations and the load/store syntax differ.
//
// WHY ByteAddressBuffer AND NOT Buffer<float>?
// dxc's SPIR-V backend maps a HLSL typed buffer onto a Vulkan TEXEL BUFFER
// (OpTypeImage ... Buffer ... R32f + OpImageRead/OpImageWrite). On the AMD RDNA3
// driver on this machine a UNIFORM_TEXEL_BUFFER descriptor aborts the process.
// ByteAddressBuffer instead produces the classic SPIR-V storage buffer
// (OpTypeStruct{OpTypeRuntimeArray float} decorated BufferBlock, Uniform storage
// class), which binds with VK_DESCRIPTOR_TYPE_STORAGE_BUFFER -- the type that works.
// See vulkan/REPORT.zh.md for the full diagnosis.
//
// Build flags:
//   D3D12 : fxc  /T cs_5_0 /E gemm_naive     (and separately /E gemm_tiled)
//   Vulkan: dxc  /spirv /T cs_6_0 /E gemm_naive  (and separately /E gemm_tiled) -DVK_VULKAN
//
// Compile-time switch (same switch on both backends):
//   IPL_DET   deterministic mode: `acc += a*b` becomes an explicitly rounded multiply
//             followed by an explicitly rounded add (`precise` forbids contraction and
//             reassociation in both the DXBC and the SPIR-V path). The K loop is a single
//             serial loop per thread, so once contraction is forbidden the result is fully
//             determined by IEEE-754 mul/add, which both backends implement exactly.
//
// Layout: C[M,N] = A[M,K] * B[K,N], all row-major float32, where B is the *pre-transposed*
// weight matrix (own W[N,K], so B = W^T is the standard "weights are [out][in]" convention
// used by every conv kernel in this project).
#ifdef VK_VULKAN
[[vk::binding(0, 0)]] ByteAddressBuffer g_a : register(t0);    // activations, M x K
[[vk::binding(1, 0)]] ByteAddressBuffer g_b : register(t1);    // weights,     N x K
[[vk::binding(2, 0)]] RWByteAddressBuffer g_c : register(u0);  // output,      M x N
[[vk::binding(3, 0)]] cbuffer Dims : register(b0) {
#else
Buffer<float> g_a : register(t0);    // activations, M x K
Buffer<float> g_b : register(t1);    // weights,     N x K (row-major, i.e. B^T)
RWBuffer<float> g_c : register(u0);  // output,      M x N
cbuffer Dims : register(b0) {
#endif
  uint g_m;
  uint g_n;
  uint g_k;
  uint g_pad;
};

groupshared float tile_a[16][17];
groupshared float tile_b[16][17];

#ifdef VK_VULKAN
#define LOAD_A(idx)  asfloat(g_a.Load((idx) * 4))
#define LOAD_B(idx)  asfloat(g_b.Load((idx) * 4))
#define STORE_C(idx, v) g_c.Store((idx) * 4, asuint(v))
#else
#define LOAD_A(idx)  g_a[idx]
#define LOAD_B(idx)  g_b[idx]
#define STORE_C(idx, v) g_c[idx] = (v)
#endif

[numthreads(16, 16, 1)]
void gemm_naive(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint row = gid.y * 16 + tid.y;
  const uint col = gid.x * 16 + tid.x;
  if (row >= g_m || col >= g_n) return;
#ifdef IPL_DET
  precise float acc = 0.0f;
#else
  float acc = 0.0f;
#endif
  for (uint k = 0; k < g_k; ++k) {
#ifdef IPL_DET
    precise float p = LOAD_A(row * g_k + k) * LOAD_B(col * g_k + k);
    acc = acc + p;
#else
    acc += LOAD_A(row * g_k + k) * LOAD_B(col * g_k + k);
#endif
  }
  STORE_C(row * g_n + col, acc);
}

// Tiled variant: one 16x16 output tile per group, both operands staged through groupshared.
// Each of the 16x16 threads loads one element of A and one of B per K-step, then all
// threads accumulate over the tile. This is the shape the conv layers will use.
//
// NOTE on reduction order: the tiled kernel accumulates k = kb+0 .. kb+15 in increasing
// order, then kb+16 .. kb+31, etc. -- i.e. the SAME serial k order as gemm_naive. So the
// two kernels differ only in where the operands come from (global vs groupshared), not in
// the accumulation order. That makes gemm_tiled a second, independent witness of the
// cross-backend comparison.
[numthreads(16, 16, 1)]
void gemm_tiled(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint row0 = gid.y * 16;
  const uint col0 = gid.x * 16;
#ifdef IPL_DET
  precise float acc = 0.0f;
#else
  float acc = 0.0f;
#endif
  for (uint kb = 0; kb < g_k; kb += 16) {
    // stage A tile: rows of A (row0..row0+15), k in kb..kb+15
    {
      const uint r = row0 + ty;
      const uint k = kb + tx;
      tile_a[ty][tx] = (r < g_m && k < g_k) ? LOAD_A(r * g_k + k) : 0.0f;
    }
    // stage B tile: B is (N x K) row-major, so B^T[k][n]; we need Bt[k][col]
    {
      const uint r = col0 + ty;   // this is the N index
      const uint k = kb + tx;
      tile_b[tx][ty] = (r < g_n && k < g_k) ? LOAD_B(r * g_k + k) : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint kk = 0; kk < 16; ++kk) {
#ifdef IPL_DET
      precise float p = tile_a[ty][kk] * tile_b[kk][tx];
      acc = acc + p;
#else
      acc += tile_a[ty][kk] * tile_b[kk][tx];
#endif
    }
    GroupMemoryBarrierWithGroupSync();
  }
  const uint row = row0 + ty;
  const uint col = col0 + tx;
  if (row < g_m && col < g_n) STORE_C(row * g_n + col, acc);
}
