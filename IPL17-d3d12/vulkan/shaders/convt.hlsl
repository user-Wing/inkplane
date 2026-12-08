// FP32 transposed convolution -- ONE source shared by the D3D12 (fxc -> DXBC) and the
// Vulkan (dxc -> SPIR-V) builds, so the two backends provably run the same arithmetic.
//
// The math body is a VERBATIM copy of IPL17-d3d12/src/shaders/convt.hlsl. Only the
// resource declarations and the load/store syntax differ.
//
// ---------------------------------------------------------------------------
// WHY ByteAddressBuffer AND NOT Buffer<float>?
// ---------------------------------------------------------------------------
// dxc's SPIR-V backend maps a HLSL *typed* buffer (Buffer<float>, which the D3D12 path
// uses as an R32_FLOAT SRV) onto a Vulkan TEXEL BUFFER:
//
//     OpTypeImage %float Buffer 2 0 0 2 R32f
//     OpImageRead / OpImageWrite
//
// That is not a SPIR-V storage buffer, and it needs
// VK_DESCRIPTOR_TYPE_{UNIFORM,STORAGE}_TEXEL_BUFFER descriptors. On the AMD RDNA3
// driver on this machine, binding a UNIFORM_TEXEL_BUFFER descriptor aborts the
// process (see REPORT.zh.md).
//
// ByteAddressBuffer instead produces the classic SPIR-V storage buffer:
//
//     OpTypeStruct { OpTypeRuntimeArray float }   decorated BufferBlock
//     OpTypePointer Uniform type.ByteAddressBuffer
//     ...                                    RWByteAddressBuffer for the output
//
// which binds with VK_DESCRIPTOR_TYPE_STORAGE_BUFFER -- the type that works, and the
// idiomatic Vulkan form.
//
// The D3D12 build keeps the original Buffer<float> form, so the two backends still
// execute the same arithmetic; only the addressing differs (byte offset vs element).
//
// Build flags:
//   D3D12 : fxc  /T cs_5_0 /E conv_transpose2d                       (no VK_VULKAN)
//   Vulkan: dxc  /spirv /T cs_6_0 /E conv_transpose2d -DVK_VULKAN
//
// Compile-time switches (both backends use the SAME switch, so "deterministic" really
// means "the same arithmetic expression", not "two similar-looking kernels"):
//
//   IPL_DET         deterministic mode. Replaces the fused multiply-add with an
//                   explicitly rounded multiply followed by an explicitly rounded add
//                   (`precise` forbids contraction and reassociation in both the DXBC and
//                   the SPIR-V path). The reduction order is a single serial loop per
//                   thread -- there is no cross-lane reduction to reorder -- so once
//                   contraction is forbidden the result is fully determined by IEEE-754
//                   mul and add, which both backends implement exactly.
//
//   IPL_CONVT_FIXED fixes a latent bug in the ORIGINAL D3D12 kernel (see the long comment
//                   at the `oy_use` computation below). It is OFF by default so that the
//                   default Vulkan build is bit-for-bit comparable with the original
//                   D3D12 build, bug included.
#ifdef VK_VULKAN
[[vk::binding(0, 0)]] ByteAddressBuffer g_in : register(t0);
[[vk::binding(1, 0)]] ByteAddressBuffer g_wt : register(t1);
[[vk::binding(2, 0)]] RWByteAddressBuffer g_out : register(u0);
[[vk::binding(3, 0)]] cbuffer Params : register(b0) {
#else
Buffer<float> g_in : register(t0);
Buffer<float> g_wt : register(t1);
RWBuffer<float> g_out : register(u0);
cbuffer Params : register(b0) {
#endif
  uint p_cin;
  uint p_cout;
  uint p_h;
  uint p_w;
  uint p_oh;
  uint p_ow;
  uint p_kh;
  uint p_kw;
  uint p_stride;
  uint p_pad_h;
  uint p_pad_w;
  uint p_oc_groups;   // number of 4-channel groups along Z
  uint p_pad1;
};

// Element accessors. On D3D12 these index a Buffer<float>; on Vulkan they load from /
// store to a byte-addressed buffer at the same element offset.
//
// NOTE the asfloat(): ByteAddressBuffer.Load() returns a uint, NOT a float. Without
// the reinterpretation the shader would convert the *integer bit pattern* to a float
// (dxc emits OpConvertUToF on the loaded uint), which silently produces garbage.
// The store side is symmetric: Store() takes a uint, so the float must be bitcast.
#ifdef VK_VULKAN
#define LOAD_IN(idx)  asfloat(g_in.Load((idx) * 4))
#define LOAD_WT(idx)  asfloat(g_wt.Load((idx) * 4))
#define STORE_OUT(idx, v) g_out.Store((idx) * 4, asuint(v))
#else
#define LOAD_IN(idx)  g_in[idx]
#define LOAD_WT(idx)  g_wt[idx]
#define STORE_OUT(idx, v) g_out[idx] = (v)
#endif

[numthreads(16, 16, 1)]
void conv_transpose2d(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint ox = gid.x * 16 + tid.x;
  const uint oy = gid.y * 16 + tid.y;

  // One thread -> one (pixel, output channel). The group covers 16x16 pixels; the dispatch
  // Z axis walks output channels in groups of 4, and within a Z slice the 4 channels are
  // distributed over tid.y/4 so that every pixel row is handled by 4 channel threads.
  //   tid.y in 0..15  ->  row = tid.y % 4 group of 4, channel slot = tid.y / 4
  // That means: for a fixed pixel row we need 4 distinct channels, so we let the Z axis
  // provide the channel and use all 16 threads for pixels of DIFFERENT rows.
  const uint oc0 = gid.z * 4 + (tid.y / 4);
  const uint row_in_tile = tid.y % 4;
  const uint oy_use = gid.y * 4 + row_in_tile;

#ifdef IPL_CONVT_FIXED
  // The row this thread actually writes is oy_use, NOT oy. The original kernel tests
  // `oy` (gid.y*16 + tid.y) in its early-out, but the row it writes is gid.y*4 + tid.y%4.
  // Because the dispatch is (ow+15)/16 x (oh+3)/4 x oc_groups, gid.y runs to (oh+3)/4,
  // so `oy >= p_oh` is true for every thread of every group with gid.y >= ceil(oh/16).
  // Consequence in the ORIGINAL D3D12 kernel: only the first 4*ceil(oh/16) output rows
  // are ever written; the remaining 75% of the output buffer is left untouched. The
  // D3D12 CPU reference only inspects the first 6 rows, so the bug was invisible.
  if (ox >= p_ow || oy_use >= p_oh) return;
#else
  if (ox >= p_ow || oy >= p_oh) return;
#endif

#ifdef IPL_DET
  precise float acc = 0.0f;
#else
  float acc = 0.0f;
#endif

  for (uint ky = 0; ky < p_kh; ++ky) {
    const int iy_signed = (int)oy_use + (int)p_pad_h - (int)ky;
    if (iy_signed < 0) continue;
    if ((iy_signed % (int)p_stride) != 0) continue;
    const uint iy = (uint)(iy_signed / (int)p_stride);
    if (iy >= p_h) continue;
    for (uint kx = 0; kx < p_kw; ++kx) {
      const int ix_signed = (int)ox + (int)p_pad_w - (int)kx;
      if (ix_signed < 0) continue;
      if ((ix_signed % (int)p_stride) != 0) continue;
      const uint ix = (uint)(ix_signed / (int)p_stride);
      if (ix >= p_w) continue;

      for (uint ic = 0; ic < p_cin; ++ic) {
        const float v = LOAD_IN((ic * p_h + iy) * p_w + ix);
        // weight layout [ic][oc][ky][kx]
        const uint wi = ((ic * p_cout + oc0) * p_kh + ky) * p_kw + kx;
#ifdef IPL_DET
        precise float p = v * LOAD_WT(wi);
        acc = acc + p;
#else
        acc = mad(v, LOAD_WT(wi), acc);
#endif
      }
    }
  }
  if (oc0 < p_cout) STORE_OUT((oc0 * p_oh + oy_use) * p_ow + ox, acc);
}
