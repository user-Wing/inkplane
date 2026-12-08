// Debug variant of the GEMM transposed convolution: one thread, one output, writes what it
// computed to a small buffer so the host can print it next to the CPU reference.
//
//   conv_transpose2d_debug: computes out[0,0,0] for a given (ky,kx) phase and writes
//   the per-phase contribution to g_dbg[oc] for oc < 16.

Buffer<float> g_in : register(t0);
Buffer<float> g_wt : register(t1);
RWBuffer<float> g_out : register(u0);
RWBuffer<float> g_dbg : register(u1);

cbuffer Params : register(b0) {
  uint p_cin;
  uint p_cout;
  uint p_h;
  uint p_w;
  uint p_oh;
  uint p_ow;
  uint p_ky;
  uint p_kx;
  uint p_stride;
  uint p_pad_h;
  uint p_pad_w;
  uint p_kh;
  uint p_kw;
  uint p_pad1;
};

[numthreads(1, 1, 1)]
void conv_transpose2d_debug(uint3 tid : SV_DispatchThreadID) {
  // Output pixel (0,0) only, and only the first 16 output channels.
  const int oy = 0, ox = 0;
  const int ky = (int)p_ky, kx = (int)p_kx;
  const int sx = (int)p_stride;
  const int iy = (oy + (int)p_pad_h - ky);
  const int ix = (ox + (int)p_pad_w - kx);
  const bool valid = (iy >= 0) && (ix >= 0) && ((iy % sx) == 0) && ((ix % sx) == 0);
  const uint uiy = valid ? (uint)(iy / sx) : 0u;
  const uint uix = valid ? (uint)(ix / sx) : 0u;

  for (uint oc = 0; oc < 16; ++oc) {
    float acc = 0.0f;
    if (valid && uiy < p_h && uix < p_w) {
      for (uint ic = 0; ic < p_cin; ++ic) {
        const float v = g_in[(ic * p_h + uiy) * p_w + uix];
        const uint wi = ((ic * p_cout + oc) * p_kh + (uint)ky) * p_kw + (uint)kx;
        acc = mad(v, g_wt[wi], acc);
      }
    }
    g_dbg[oc] = acc;
  }
  g_out[0] = g_dbg[0];
}
