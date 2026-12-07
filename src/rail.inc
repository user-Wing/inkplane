  // IP10C entry-edge prediction and cyclic alignment, on one component.
  // Included inside Pic; no reconstructed samples beyond the causal edges.
  // At slope -16 the last projected sample has index len-1+2*other;
  // the last cubic tap can need two more. Index -1 is the common corner.
  struct RailEdges { int p[2][99]; int end[2]; int mask = 0; };
  struct RailPick { int axis = 0, slope = 0; };

  RailEdges railEdges(int x, int y, int bw, int bh) const {
    RailEdges e{};
    if (bw <= 0 || bh <= 0 || bw > 32 || bh > 32 || std::max(bw, bh) < 8 ||
        x <= 0 || y <= 0 || x > w - bw || y > h - bh) return e;
    const int minSpan = std::max(3 * (1 << (d - 8)), (q + 3) / 4);
    for (int axis = 0; axis < 2; ++axis) {
      const int len = axis ? bh : bw;
      e.p[axis][0] = ref(x - 1, y - 1);
      int lo = mx, hi = 0;
      for (int k = 0; k < len; ++k) {
        const int z = axis ? ref(x - 1, y + k) : ref(x + k, y - 1);
        e.p[axis][k + 1] = z;
        lo = std::min(lo, z);
        hi = std::max(hi, z);
      }
      e.end[axis] = len;
      if (hi - lo < minSpan) continue;
      e.mask |= 1 << axis;
      if (!(railTools & T_EXTEND)) continue;
      const int other = axis ? bw : bh;
      // Only already completed cells in the current causal history are valid.
      // In branch trials Vegas restores these markers together with the pixels.
      for (int k = len; k < len + 2 * other + 2; ++k) {
        const int xx = axis ? x - 1 : x + k, yy = axis ? y + k : y - 1;
        if (xx >= w || yy >= h || modeMap[mapIdx(W, xx, yy)] == 0xFF) break;
        e.p[axis][k + 1] = ref(xx, yy);
        ++e.end[axis];
      }
    }
    return e;
  }

  static int railInterp(const int* edge, int len, int z) {
    // Floor rather than truncation or an implementation-defined signed shift.
    const int k = z >= 0 ? z / 8 : -((-z + 7) / 8);
    const int f = z - 8 * k;
    const auto at = [&](int a) { return edge[clampi(a, -1, len - 1) + 1]; };
    const int l = at(k);
    if (f == 0) return l;
    const int r = at(k + 1), back = at(k - 1), fore = at(k + 2);
    const int lin = ((8 - f) * l + f * r + 4) / 8;
    const I curve = I(f) * (8 - f) * ((8 - f) * (2 * l - back - r) + f * (2 * r - l - fore));
    return clampi(lin + rnd(curve, 1024), std::min(l, r), std::max(l, r));
  }

  static constexpr int railSlopes[9] = {0, -3, 3, -6, 6, -10, 10, -16, 16};
  static int railValue(const RailEdges& e, int len, int otherLen, int axis,
                       int u, int v, int slope, bool cross) {
    const int z = 8 * u - slope * (v + 1);
    // z < -8 implies slope > 0; the through-corner path keeps the old bound.
    if (cross && z < -8)
      return railInterp(e.p[axis ^ 1], otherLen, 8 * v - rnd(64 * (u + 1), slope));
    return railInterp(e.p[axis], slope < 0 ? e.end[axis] : len, z);
  }

  void railPredict(const RailEdges& e, int bw, int bh, int axis, int slope, int* pr) const {
    const int len = axis ? bh : bw, other = axis ? bw : bh;
    const bool cross = (railTools & T_CROSS) && slope > 0;
    for (int j = 0; j < bh; ++j)
      for (int i = 0; i < bw; ++i)
        pr[j * bw + i] = railValue(e, len, other, axis, axis ? j : i, axis ? i : j, slope, cross);
  }

  static void railWalsh(int a, int b, int c, int d, int* out) {
    out[0] = (a + b) + (c + d); out[1] = (a - b) + (c - d);
    out[2] = (a + b) - (c + d); out[3] = (a - b) - (c - d);
  }

  // Sum tiled 4x4 Hadamard magnitudes after removing the global residual mean.
  // Unlike raw SSE this preserves proposals that a cheap DC correction can fix.
  static I railAcSatd(const int* res, int sw, int sh) {
    int dc[64], ndc = 0;
    I ac = 0, sum = 0;
    for (int y = 0; y < sh; y += 4)
      for (int x = 0; x < sw; x += 4) {
        int h[4][4];
        for (int j = 0; j < 4; ++j) {
          const int* r = res + (y + j) * sw + x;
          railWalsh(r[0], r[1], r[2], r[3], h[j]);
        }
        for (int i = 0; i < 4; ++i) {
          int v[4];
          railWalsh(h[0][i], h[1][i], h[2][i], h[3][i], v);
          if (i) ac += abs(v[0]);
          else { dc[ndc++] = v[0]; sum += v[0]; }
          for (int k = 1; k < 4; ++k) ac += abs(v[k]);
        }
      }
    const int mean = rnd(sum, ndc);
    for (int i = 0; i < ndc; ++i) ac += abs(dc[i] - mean);
    return ac;
  }

  std::array<RailPick, 4> railShortlist(int x, int y, int bw, int bh, const RailEdges& e) const {
    const int stride = std::max(bw, bh) >= 16 ? 2 : 1, sw = bw / stride, sh = bh / stride;
    std::array<RailPick, 4> picks{{{-1, 0}, {-1, 0}, {-1, 0}, {-1, 0}}};
    for (int axis = 0; axis < 2; ++axis) {
      if (!(e.mask & (1 << axis))) continue;
      ck(enc);
      const int len = axis ? bh : bw, other = axis ? bw : bh;
      I best = INT64_MAX, bestAc = INT64_MAX;
      RailPick acPick{axis, 0};
      for (const int slope : railSlopes) {
        I sse = 0;
        int res[32 * 32], k = 0;
        const bool cross = (railTools & T_CROSS) && slope > 0;
        for (int j = 0; j < bh; j += stride)
          for (int i = 0; i < bw; i += stride) {
            const int p = railValue(e, len, other, axis, axis ? j : i, axis ? i : j, slope, cross);
            const int delta = src[size_t(y + j) * W + x + i] - p;
            sse += I(delta) * delta;
            if (extraRailSlope) res[k++] = delta;
          }
        if (sse < best) {
          best = sse;
          picks[axis] = {axis, slope};
        }
        if (extraRailSlope) {
          const I ac = railAcSatd(res, sw, sh);
          if (ac < bestAc) { bestAc = ac; acPick.slope = slope; }
        }
      }
      if (extraRailSlope && acPick.slope != picks[axis].slope) picks[axis + 2] = acPick;
    }
    return picks;
  }

  void railMap(int bw, int bh, int axis, int slope, int* dst) const {
    const int len = axis ? bh : bw;
    // Shift each rail cyclically in its own direction and map back to the
    // original bw-by-bh layout. Axis 1 shifts columns without transposing.
    for (int j = 0; j < bh; ++j)
      for (int i = 0; i < bw; ++i) {
        const int u = axis ? j : i, v = axis ? i : j;
        int up = (u - rnd(I(slope) * v, 8)) % len;
        if (up < 0) up += len;
        dst[j * bw + i] = axis ? up * bw + v : v * bw + up;
      }
  }
