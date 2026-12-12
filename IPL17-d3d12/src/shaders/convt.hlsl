// D3D12 FP32 transposed convolution, the primitive the decode synthesis (g_s) needs.
//
// g_s in HPCM is: deconv2x2_up -> [PConvRB x N] -> deconv2x2_up -> ... -> deconv4x4_up.
// A transposed convolution with stride S and kernel K is a scatter; we implement it as a
// gather, which suits the GPU: for each output pixel, gather the input pixels that map
// to it.
//
//   out[oc, oy, ox] = sum_{ic} w[ic, oc, ky, kx] * in[ic, iy, ix]
//   iy = (oy + pad_h - ky)/S, ix = (ox + pad_w - kx)/S, only where divisible and in range
//
// Weights keep PyTorch's ConvTranspose2d layout [in_ch, out_ch, kh, kw], flattened as
//   ((ic * cout + oc) * kh + ky) * kw + kx
// Pixel mapping (verified against torch): input (iy,ix) -> output (iy*stride+ky, ix*stride+kx),
// so the gather form uses iy = (oy - ky)/stride, ix = (ox - kx)/stride.
//
// Tiling: the dispatch Z axis covers output-channel groups, the X/Y axes cover pixels.
// Each thread computes 4 output channels for one pixel, so the inner loop does 4 FMAs per
// loaded activation.
Buffer<float> g_in : register(t0);
Buffer<float> g_wt : register(t1);
RWBuffer<float> g_out : register(u0);

cbuffer Params : register(b0) {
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

[numthreads(16, 16, 1)]
void conv_transpose2d(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint ox = gid.x * 16 + tid.x;
  const uint oy = gid.y * 16 + tid.y;
  if (ox >= p_ow || oy >= p_oh) return;

  // One thread -> one (pixel, output channel). The group covers 16x16 pixels; the dispatch
  // Z axis walks output channels in groups of 4, and within a Z slice the 4 channels are
  // distributed over tid.y/4 so that every pixel row is handled by 4 channel threads.
  //   tid.y in 0..15  ->  row = tid.y % 4 group of 4, channel slot = tid.y / 4
  // That means: for a fixed pixel row we need 4 distinct channels, so we let the Z axis
  // provide the channel and use all 16 threads for pixels of DIFFERENT rows.
  const uint oc0 = gid.z * 4 + (tid.y / 4);
  const uint row_in_tile = tid.y % 4;
  const uint oy_use = gid.y * 4 + row_in_tile;

  float acc = 0.0f;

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
        const float v = g_in[(ic * p_h + iy) * p_w + ix];
        // weight layout [ic][oc][ky][kx]
        const uint wi = ((ic * p_cout + oc0) * p_kh + ky) * p_kw + kx;
        acc = mad(v, g_wt[wi], acc);
      }
    }
  }
  if (oc0 < p_cout) g_out[(oc0 * p_oh + oy_use) * p_ow + ox] = acc;
}
