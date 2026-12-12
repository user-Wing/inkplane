// D3D12 FP32 transposed convolution, register-tiled GEMM form.
//
// Why this shape
// -------------
// The naive version (one thread per output pixel, gathering from global memory) was
// numerically correct but reached only ~170 GFLOP/s, while torch's MKL path reaches
// ~650 GFLOP/s on this machine: every output pixel re-read the whole weight tensor.
//
// A transposed convolution is a scatter: input pixel (iy,ix) contributes to output
// (iy*S+ky, ix*S+kx). Equivalently, for output pixel (oy,ox):
//
//   out[oc,oy,ox] = sum_ic sum_{ky,kx valid} W[ic,oc,ky,kx] * in[ic, (oy-ky)/S, (ox-kx)/S]
//
// For a FIXED phase (ky,kx) the set of contributing input pixels is the same for every
// output channel, and the weight matrix W[:,:,ky,kx] is shared across all output pixels.
// So each phase is a GEMM:  out[:, phase-pixels] = W_phase @ in[:, phase-pixels].
//
// We therefore run one dispatch per phase and ACCUMULATE into the output.
//
//   weight layout: g_wt[ic][oc][ky][kx]  (torch ConvTranspose2d layout, unchanged)
//   input layout : g_in[ic][h][w]
//   output       : g_out[oc][oh][ow]
//
// Thread mapping: 16x16 threads per group.
//   - a group covers TILE output pixels in X and TILE output pixels in Y
//   - the dispatch Z axis walks output channels, REG channels per step
// Each thread owns REG output channels x REG output pixels, accumulated in registers.

#define TILE 16
#define REG 4

Buffer<float> g_in : register(t0);
Buffer<float> g_wt : register(t1);
RWBuffer<float> g_out : register(u0);
RWBuffer<float> g_dbg : register(u1);   // debug dump: one thread's REG x REG block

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

groupshared float s_w[REG][TILE];   // [output-channel slot][input channel within block]

[numthreads(16, 16, 1)]
void conv_transpose2d_gemm(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
  const uint tx = tid.x;
  const uint ty = tid.y;
  // Each thread owns REG columns and REG rows of output.
  const uint ox0 = (gid.x * TILE + tx) * REG;
  const uint oy0 = (gid.y * TILE + ty) * REG;
  const uint oc0 = gid.z * REG;

  float acc[REG][REG];
  [unroll]
  for (uint r = 0; r < REG; ++r)
    [unroll]
    for (uint c = 0; c < REG; ++c) acc[r][c] = 0.0f;

  // Input coordinates for each of the REG output pixels this thread owns.
  //
  // A transposed convolution is a SCATTER: input pixel (iy,ix) contributes to output
  // (iy*S+ky, ix*S+kx). For a given output pixel (oy,ox) the contributing phase is the
  // one where oy == iy*S+ky, i.e. (oy - ky) must be a non-negative multiple of S.
  //
  // These are kept as separate scalars rather than an array on purpose: indexing a small
  // local array with a loop variable produced shifted values in fxc, so the coordinates
  // avoid arrays entirely.
  const int sx = (int)p_stride;
  const int ky = (int)p_ky;
  const int kx = (int)p_kx;

  const int oyA = (int)(oy0 + 0) + (int)p_pad_h - ky;
  const int oyB = (int)(oy0 + 1) + (int)p_pad_h - ky;
  const int oyC = (int)(oy0 + 2) + (int)p_pad_h - ky;
  const int oyD = (int)(oy0 + 3) + (int)p_pad_h - ky;
  const int oxA = (int)(ox0 + 0) + (int)p_pad_w - kx;
  const int oxB = (int)(ox0 + 1) + (int)p_pad_w - kx;
  const int oxC = (int)(ox0 + 2) + (int)p_pad_w - kx;
  const int oxD = (int)(ox0 + 3) + (int)p_pad_w - kx;

  const bool oyAv = (oyA >= 0) && ((oyA % sx) == 0);
  const bool oyBv = (oyB >= 0) && ((oyB % sx) == 0);
  const bool oyCv = (oyC >= 0) && ((oyC % sx) == 0);
  const bool oyDv = (oyD >= 0) && ((oyD % sx) == 0);
  const bool oxAv = (oxA >= 0) && ((oxA % sx) == 0);
  const bool oxBv = (oxB >= 0) && ((oxB % sx) == 0);
  const bool oxCv = (oxC >= 0) && ((oxC % sx) == 0);
  const bool oxDv = (oxD >= 0) && ((oxD % sx) == 0);

  const int iyA = oyAv ? (oyA / sx) : -1;
  const int iyB = oyBv ? (oyB / sx) : -1;
  const int iyC = oyCv ? (oyC / sx) : -1;
  const int iyD = oyDv ? (oyD / sx) : -1;
  const int ixA = oxAv ? (oxA / sx) : -1;
  const int ixB = oxBv ? (oxB / sx) : -1;
  const int ixC = oxCv ? (oxC / sx) : -1;
  const int ixD = oxDv ? (oxD / sx) : -1;

  for (uint ic0 = 0; ic0 < p_cin; ic0 += TILE) {
    // Stage the weight tile: s_w[reg_slot][t] = W[ic0+t][oc0+reg_slot][ky][kx]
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
      // Load this thread's REG x REG input patch once; reused for all REG channels.
      const uint ia = (uint)iyA * p_w + (uint)ixA;
      const uint ib = (uint)iyB * p_w + (uint)ixA;
      const uint ic_ = (uint)iyC * p_w + (uint)ixA;
      const uint id = (uint)iyD * p_w + (uint)ixA;
      const uint ja = (uint)iyA * p_w + (uint)ixB;
      const uint jb = (uint)iyB * p_w + (uint)ixB;
      const uint jc = (uint)iyC * p_w + (uint)ixB;
      const uint jd = (uint)iyD * p_w + (uint)ixB;
      const uint ka = (uint)iyA * p_w + (uint)ixC;
      const uint kb = (uint)iyB * p_w + (uint)ixC;
      const uint kc = (uint)iyC * p_w + (uint)ixC;
      const uint kd = (uint)iyD * p_w + (uint)ixC;
      const uint la = (uint)iyA * p_w + (uint)ixD;
      const uint lb = (uint)iyB * p_w + (uint)ixD;
      const uint lc = (uint)iyC * p_w + (uint)ixD;
      const uint ld = (uint)iyD * p_w + (uint)ixD;
      const uint base = ic * p_h * p_w;
      const bool va0 = oyAv && oxAv && (uint)iyA < p_h && (uint)ixA < p_w;
      const bool va1 = oyAv && oxBv && (uint)iyA < p_h && (uint)ixB < p_w;
      const bool va2 = oyAv && oxCv && (uint)iyA < p_h && (uint)ixC < p_w;
      const bool va3 = oyAv && oxDv && (uint)iyA < p_h && (uint)ixD < p_w;
      const bool vb0 = oyBv && oxAv && (uint)iyB < p_h && (uint)ixA < p_w;
      const bool vb1 = oyBv && oxBv && (uint)iyB < p_h && (uint)ixB < p_w;
      const bool vb2 = oyBv && oxCv && (uint)iyB < p_h && (uint)ixC < p_w;
      const bool vb3 = oyBv && oxDv && (uint)iyB < p_h && (uint)ixD < p_w;
      const bool vc0 = oyCv && oxAv && (uint)iyC < p_h && (uint)ixA < p_w;
      const bool vc1 = oyCv && oxBv && (uint)iyC < p_h && (uint)ixB < p_w;
      const bool vc2 = oyCv && oxCv && (uint)iyC < p_h && (uint)ixC < p_w;
      const bool vc3 = oyCv && oxDv && (uint)iyC < p_h && (uint)ixD < p_w;
      const bool vd0 = oyDv && oxAv && (uint)iyD < p_h && (uint)ixA < p_w;
      const bool vd1 = oyDv && oxBv && (uint)iyD < p_h && (uint)ixB < p_w;
      const bool vd2 = oyDv && oxCv && (uint)iyD < p_h && (uint)ixC < p_w;
      const bool vd3 = oyDv && oxDv && (uint)iyD < p_h && (uint)ixD < p_w;
      const float a00 = va0 ? g_in[base + ia] : 0.0f;
      const float a01 = va1 ? g_in[base + ja] : 0.0f;
      const float a02 = va2 ? g_in[base + ka] : 0.0f;
      const float a03 = va3 ? g_in[base + la] : 0.0f;
      const float a10 = vb0 ? g_in[base + ib] : 0.0f;
      const float a11 = vb1 ? g_in[base + jb] : 0.0f;
      const float a12 = vb2 ? g_in[base + kb] : 0.0f;
      const float a13 = vb3 ? g_in[base + lb] : 0.0f;
      const float a20 = vc0 ? g_in[base + ic_] : 0.0f;
      const float a21 = vc1 ? g_in[base + jc] : 0.0f;
      const float a22 = vc2 ? g_in[base + kc] : 0.0f;
      const float a23 = vc3 ? g_in[base + lc] : 0.0f;
      const float a30 = vd0 ? g_in[base + id] : 0.0f;
      const float a31 = vd1 ? g_in[base + jd] : 0.0f;
      const float a32 = vd2 ? g_in[base + kd] : 0.0f;
      const float a33 = vd3 ? g_in[base + ld] : 0.0f;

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

  // Write out. The host zeroes the output before the phase sequence, and every phase
  // ACCUMULATES: with KH > S a single output pixel can receive contributions from more
  // than one ky (and more than one kx), so += is required in general.
  //
  // A pixel that this phase does not own has acc == 0, so writing it adds nothing.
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
  // Debug dump for the first thread of the first group. Each phase writes to its own
  // slot so we can tell which phase produced which values.
  if (gid.x == 0 && gid.y == 0 && gid.z == 0 && tid.x == 0 && tid.y == 0) {
    const uint slot = p_ky * 2 + p_kx;
    [unroll]
    for (uint r = 0; r < REG; ++r)
      [unroll]
      for (uint c = 0; c < REG; ++c) g_dbg[slot * 16 + r * REG + c] = acc[r][c];
    g_dbg[64 + slot] = (float)iyA;
    g_dbg[65 + slot] = (float)iyB;
    g_dbg[66 + slot] = (float)iyC;
    g_dbg[67 + slot] = (float)iyD;
    g_dbg[68 + slot] = (float)ixA;
    g_dbg[69 + slot] = (float)ixB;
    g_dbg[70 + slot] = (float)ixC;
    g_dbg[71 + slot] = (float)ixD;
    g_dbg[72 + slot] = (float)ky;
    g_dbg[73 + slot] = (float)kx;
    g_dbg[74 + slot] = (float)oy0;
    g_dbg[75 + slot] = (float)ox0;
    g_dbg[76 + slot] = (float)acc[0][0];
    g_dbg[77 + slot] = (float)acc[1][0];
    g_dbg[78 + slot] = (float)acc[0][1];
    g_dbg[79 + slot] = (float)acc[1][1];
  }
}
