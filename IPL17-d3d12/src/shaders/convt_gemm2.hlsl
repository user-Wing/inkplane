// D3D12 FP32 transposed convolution: gather coordinates (verified) + shared-memory weight
// reuse (for arithmetic intensity).
//
// The gather form of a transposed convolution is:
//   out[oc,oy,ox] = sum_ic sum_{ky,kx valid} W[ic,oc,ky,kx] * in[ic, iy, ix]
//   iy = (oy + pad_h - ky)/S, ix = (ox + pad_w - kx)/S, valid when divisible and in range
// This was verified against torch (maxdiff 4.5e-8) in the CPU reference of the bench.
//
// The naive version re-read the weight tensor for every output pixel and reached only
// ~170 GFLOP/s (torch's MKL path reaches ~650). Here the weight tile for a fixed
// (ky,kx) phase is staged in groupshared memory once per channel block, so every thread
// reuses it across its output pixels.
//
// Thread mapping: 16x16 threads per group.
//   - group covers TILE output columns and TILE output rows
//   - dispatch Z walks output channels, REG channels per step
// Each thread owns REG output channels x REG output pixels.
//
// Because a phase owns only the output pixels with (oy % S) == (ky % S), threads whose
// pixels belong to another phase write zero; the host sums the phases.

#define TILE 16
#define REG 4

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
  uint p_ky;
  uint p_kx;
  uint p_stride;
  uint p_pad_h;
  uint p_pad_w;
  uint p_kh;
  uint p_kw;
  uint p_pad1;
};

groupshared float s_w[REG][TILE];   // [output-channel slot][input channel in block]

[numthreads(16, 16, 1)]
void conv_transpose2d_gemm2(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint tx = tid.x;
  const uint ty = tid.y;
  const uint ox0 = (gid.x * TILE + tx) * REG;
  const uint oy0 = (gid.y * TILE + ty) * REG;
  const uint oc0 = gid.z * REG;

  const int sx = (int)p_stride;
  const int ky = (int)p_ky;
  const int kx = (int)p_kx;
  const int padh = (int)p_pad_h;
  const int padw = (int)p_pad_w;

  // ---- coordinates, kept as scalars (no small-array indexing) ----
  const int oyA = (int)(oy0 + 0) + padh - ky;
  const int oyB = (int)(oy0 + 1) + padh - ky;
  const int oyC = (int)(oy0 + 2) + padh - ky;
  const int oyD = (int)(oy0 + 3) + padh - ky;
  const int oxA = (int)(ox0 + 0) + padw - kx;
  const int oxB = (int)(ox0 + 1) + padw - kx;
  const int oxC = (int)(ox0 + 2) + padw - kx;
  const int oxD = (int)(ox0 + 3) + padw - kx;

  const bool yA = (oyA >= 0) && ((oyA % sx) == 0);
  const bool yB = (oyB >= 0) && ((oyB % sx) == 0);
  const bool yC = (oyC >= 0) && ((oyC % sx) == 0);
  const bool yD = (oyD >= 0) && ((oyD % sx) == 0);
  const bool xA = (oxA >= 0) && ((oxA % sx) == 0);
  const bool xB = (oxB >= 0) && ((oxB % sx) == 0);
  const bool xC = (oxC >= 0) && ((oxC % sx) == 0);
  const bool xD = (oxD >= 0) && ((oxD % sx) == 0);

  const int iyA = yA ? (oyA / sx) : -1;
  const int iyB = yB ? (oyB / sx) : -1;
  const int iyC = yC ? (oyC / sx) : -1;
  const int iyD = yD ? (oyD / sx) : -1;
  const int ixA = xA ? (oxA / sx) : -1;
  const int ixB = xB ? (oxB / sx) : -1;
  const int ixC = xC ? (oxC / sx) : -1;
  const int ixD = xD ? (oxD / sx) : -1;

  float acc[REG][REG];
  [unroll]
  for (uint r = 0; r < REG; ++r)
    [unroll]
    for (uint c = 0; c < REG; ++c) acc[r][c] = 0.0f;

  for (uint ic0 = 0; ic0 < p_cin; ic0 += TILE) {
    // Stage the weight tile: s_w[r][t] = W[ic0+t][oc0+r][ky][kx]
    for (uint idx = tid.y * 16 + tid.x; idx < REG * TILE; idx += 256) {
      const uint r = idx / TILE;
      const uint t = idx % TILE;
      const uint ic = ic0 + t;
      const uint oc = oc0 + r;
      s_w[r][t] = (oc < p_cout && ic < p_cin)
                      ? g_wt[((ic * p_cout + oc) * p_kh + (uint)ky) * p_kw + (uint)kx]
                      : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint t = 0; t < TILE; ++t) {
      const uint ic = ic0 + t;
      if (ic >= p_cin) break;
      const uint base = ic * p_h * p_w;
      const uint pA = (uint)iyA * p_w;
      const uint pB = (uint)iyB * p_w;
      const uint pC = (uint)iyC * p_w;
      const uint pD = (uint)iyD * p_w;
      const bool vAA = yA && xA && (uint)iyA < p_h && (uint)ixA < p_w;
      const bool vAB = yA && xB && (uint)iyA < p_h && (uint)ixB < p_w;
      const bool vAC = yA && xC && (uint)iyA < p_h && (uint)ixC < p_w;
      const bool vAD = yA && xD && (uint)iyA < p_h && (uint)ixD < p_w;
      const bool vBA = yB && xA && (uint)iyB < p_h && (uint)ixA < p_w;
      const bool vBB = yB && xB && (uint)iyB < p_h && (uint)ixB < p_w;
      const bool vBC = yB && xC && (uint)iyB < p_h && (uint)ixC < p_w;
      const bool vBD = yB && xD && (uint)iyB < p_h && (uint)ixD < p_w;
      const bool vCA = yC && xA && (uint)iyC < p_h && (uint)ixA < p_w;
      const bool vCB = yC && xB && (uint)iyC < p_h && (uint)ixB < p_w;
      const bool vCC = yC && xC && (uint)iyC < p_h && (uint)ixC < p_w;
      const bool vCD = yC && xD && (uint)iyC < p_h && (uint)ixD < p_w;
      const bool vDA = yD && xA && (uint)iyD < p_h && (uint)ixA < p_w;
      const bool vDB = yD && xB && (uint)iyD < p_h && (uint)ixB < p_w;
      const bool vDC = yD && xC && (uint)iyD < p_h && (uint)ixC < p_w;
      const bool vDD = yD && xD && (uint)iyD < p_h && (uint)ixD < p_w;

      const float a00 = vAA ? g_in[base + pA + (uint)ixA] : 0.0f;
      const float a01 = vAB ? g_in[base + pA + (uint)ixB] : 0.0f;
      const float a02 = vAC ? g_in[base + pA + (uint)ixC] : 0.0f;
      const float a03 = vAD ? g_in[base + pA + (uint)ixD] : 0.0f;
      const float a10 = vBA ? g_in[base + pB + (uint)ixA] : 0.0f;
      const float a11 = vBB ? g_in[base + pB + (uint)ixB] : 0.0f;
      const float a12 = vBC ? g_in[base + pB + (uint)ixC] : 0.0f;
      const float a13 = vBD ? g_in[base + pB + (uint)ixD] : 0.0f;
      const float a20 = vCA ? g_in[base + pC + (uint)ixA] : 0.0f;
      const float a21 = vCB ? g_in[base + pC + (uint)ixB] : 0.0f;
      const float a22 = vCC ? g_in[base + pC + (uint)ixC] : 0.0f;
      const float a23 = vCD ? g_in[base + pC + (uint)ixD] : 0.0f;
      const float a30 = vDA ? g_in[base + pD + (uint)ixA] : 0.0f;
      const float a31 = vDB ? g_in[base + pD + (uint)ixB] : 0.0f;
      const float a32 = vDC ? g_in[base + pD + (uint)ixC] : 0.0f;
      const float a33 = vDD ? g_in[base + pD + (uint)ixD] : 0.0f;

      const float w0 = s_w[0][t], w1 = s_w[1][t], w2 = s_w[2][t], w3 = s_w[3][t];
      acc[0][0] = mad(a00, w0, acc[0][0]);
      acc[0][1] = mad(a01, w0, acc[0][1]);
      acc[0][2] = mad(a02, w0, acc[0][2]);
      acc[0][3] = mad(a03, w0, acc[0][3]);
      acc[1][0] = mad(a10, w1, acc[1][0]);
      acc[1][1] = mad(a11, w1, acc[1][1]);
      acc[1][2] = mad(a12, w1, acc[1][2]);
      acc[1][3] = mad(a13, w1, acc[1][3]);
      acc[2][0] = mad(a20, w2, acc[2][0]);
      acc[2][1] = mad(a21, w2, acc[2][1]);
      acc[2][2] = mad(a22, w2, acc[2][2]);
      acc[2][3] = mad(a23, w2, acc[2][3]);
      acc[3][0] = mad(a30, w3, acc[3][0]);
      acc[3][1] = mad(a31, w3, acc[3][1]);
      acc[3][2] = mad(a32, w3, acc[3][2]);
      acc[3][3] = mad(a33, w3, acc[3][3]);
    }
    GroupMemoryBarrierWithGroupSync();
  }

  // Write out. The host zeroes the buffer first; phases accumulate.
  [unroll]
  for (uint r = 0; r < REG; ++r) {
    const uint oc = oc0 + r;
    if (oc >= p_cout) break;
    [unroll]
    for (uint c = 0; c < REG; ++c) {
      const uint ox = ox0 + c;
      const uint oy = oy0 + r;
      if (ox < p_ow && oy < p_oh) {
        const uint idx = (oc * p_oh + oy) * p_ow + ox;
        g_out[idx] = g_out[idx] + acc[r][c];
      }
    }
  }
}
