  // IP10C adaptive residual predictor, adapted to one rectangular chroma
  // component at its native depth. Included within Pic.
  struct AdaptivePrediction { int base, grad, l, t, ul; };
  struct AdaptiveContext { int a, n, b; };

  size_t adaptivePos(int x, int y, int axis, int u, int v) const {
    return size_t(y + (axis ? u : v)) * W + x + (axis ? v : u);
  }

  template <bool Oracle>
  AdaptivePrediction adaptivePredict(int x, int y, int ulen, int axis, int type,
                                     int u, int v, int unit) const {
    auto sample = [&](int a, int b) {
      a = clampi(a, -1, ulen - 1);
      b = std::max(-2, b);
      // On row v, callers only ask for a < u. Rows v-1 and v-2 (or
      // columns for axis 1) can be read across their entire causal extent.
      if constexpr (Oracle) {
        if (a >= 0 && b >= 0) return src[adaptivePos(x, y, axis, a, b)];
      }
      return ref(x + (axis ? b : a), y + (axis ? a : b));
    };
    const int l = sample(u - 1, v), t = sample(u, v - 1), ul = sample(u - 1, v - 1);
    const int tr = sample(u + 1, v - 1), tt = sample(u, v - 2);
    const int ll = u > 1 ? sample(u - 2, v) : l;
    const int dx = abs(t - ul) + abs(t - tr) + abs(l - ll);
    const int dy = abs(l - ul) + abs(tt - t) + abs(tr - sample(u + 1, v - 2));
    const int med = clampi(l + t - ul, std::min(l, t), std::max(l, t));
    AdaptivePrediction pred{med, dx + dy, l, t, ul};
    if (type == 1) {
      // Explicit signed rounding before clipping the smix to the reference
      // range. Positive numerators match the original (numerator + 3) / 6.
      const int sm = clampi(rnd(3 * (l + t) + tr - ul, 6),
                            std::min(std::min(l, t), tr), std::max(std::max(l, t), tr));
      const int k = dx - dy, mag = abs(k), base = k > 0 ? t : l;
      pred.base = mag < 6 * unit ? sm : mag > 44 * unit ? base :
                  mag > 18 * unit ? (3 * base + sm + 2) / 4 : (base + sm + 1) / 2;
    } else if (type == 2) {
      static constexpr int slopes[] = {0, -4, 4, -8, 8, -16, 16};
      int best = INT32_MAX, roll = t;
      for (const int s : slopes) {
        auto warp = [&](int a, int b) {
          const int z = 8 * a - s;
          // Floor, not C++'s truncation toward zero or a signed right shift.
          const int i = z >= 0 ? z / 8 : -((-z + 7) / 8);
          const int f = z - 8 * i;
          return ((8 - f) * sample(i, b) + f * sample(i + 1, b) + 4) / 8;
        };
        const int loss = 3 * abs(l - warp(u - 1, v - 1)) + abs(t - warp(u, v - 2)) +
                         abs(tr - warp(u + 1, v - 2)) + abs(ul - warp(u - 1, v - 2)) +
                         ((abs(s) + 3) / 8) * unit;
        if (loss < best) {
          best = loss;
          roll = warp(u, v - 1);
        }
      }
      pred.base = abs(med - roll) < 8 * unit ? (med + roll + 1) / 2 : roll;
    }
    return pred;
  }

  bool adaptiveExtent(int x, int y, int bw, int bh) const {
    const int side = std::max(bw, bh);
    return x >= 2 && y >= 2 && bw > 0 && bh > 0 && (side == 8 || side == 16) &&
           x <= w - bw && y <= h - bh;
  }

  std::array<int, 2> adaptiveShortlist(int x, int y, int bw, int bh) const {
    ck(enc && adaptiveExtent(x, y, bw, bh));
    const int unit = 1 << (d - 8);
    std::array<int, 2> ids{-1, -1};
    std::array<I, 2> costs{INT64_MAX, INT64_MAX};
    for (int id = 0; id < 6; ++id) {
      const int axis = id & 1, type = id / 2;
      const int ulen = axis ? bh : bw, vlen = axis ? bw : bh;
      I cost = 0;
      for (int v = 0; v < vlen; v += 2)
        for (int u = 0; u < ulen; u += 2) {
          const auto p = adaptivePredict<true>(x, y, ulen, axis, type, u, v, unit);
          const I e = abs(src[adaptivePos(x, y, axis, u, v)] - p.base);
          cost += std::min(e * e, I(12) * unit * e + I(24) * unit * unit);
        }
      // Iteration is in ascending id, so strict comparisons preserve the
      // smaller id in either position of the two-element shortlist.
      if (cost < costs[0]) {
        costs[1] = costs[0];
        ids[1] = ids[0];
        costs[0] = cost;
        ids[0] = id;
      } else if (cost < costs[1]) {
        costs[1] = cost;
        ids[1] = id;
      }
    }
    return ids;
  }

  int adaptiveRice(int base, int k, int level) {
    const int word = enc ? 2 * (abs(level) - 1) + (level < 0) : 0;
    const int qword = word >> k;
    io.bucket = B_LEVEL;
    int quot = 0;
    while (quot < 4 && io.bit(base + 1 + quot, qword > quot)) ++quot;
    if (quot == 4) {
      const int a = enc ? qword - 3 : 1;
      int group = 0;
      while (group < 16 && io.bit(base + 5 + std::min(group, 3), a >= (2 << group))) ++group;
      // The leading 1 is implicit, including group 16 where the unary
      // prefix reached its limit. Send the remaining bits MSB first.
      int escape = 1 << group;
      for (int j = group - 1; j >= 0; --j)
        escape |= io.bit(CX_ADAPT_ESCAPE + j, (a >> j) & 1) << j;
      quot = 3 + escape;
    }
    io.bucket = B_LOW;
    int decoded = quot << k;
    for (int j = k - 1; j >= 0; --j)
      decoded |= io.bit(base + 9 + j, (word >> j) & 1) << j;
    const int mag = (decoded >> 1) + 1;
    return (decoded & 1) ? -mag : mag;
  }

  int adaptiveLeaf(int x, int y, int bw, int bh, int axis, int type, int stepId) {
    ck(adaptiveExtent(x, y, bw, bh));
    ck(!enc || (axis >= 0 && axis < 2 && type >= 0 && type < 3 && stepId >= 0 && stepId < 3));
    io.bucket = B_MODE;
    axis = io.bit(CX_ADAPT_PARAM, axis);
    type = io.fixed(CX_ADAPT_PARAM + 1, 2, type);
    stepId = io.fixed(CX_ADAPT_PARAM + 3, 2, stepId);
    ck(type < 3 && stepId < 3);

    static constexpr int numerators[] = {5, 7, 10};
    const int step = std::max(1, (q * numerators[stepId] + 4) / 8);
    const int maxMag = (mx + step / 2) / step;
    const int unit = 1 << (d - 8);
    const int ulen = axis ? bh : bw, vlen = axis ? bw : bh;
    AdaptiveContext states[12];
    for (int i = 0; i < 12; ++i) states[i] = {3 + 2 * (i % 6), 4, 0};
    bool nonzero[16 * 16]{};
    bool any = false;
    for (int v = 0; v < vlen; ++v)
      for (int u = 0; u < ulen; ++u) {
        const auto pr = adaptivePredict<false>(x, y, ulen, axis, type, u, v, unit);
        const int g = pr.grad / step;
        const int bucket = g == 0 ? 0 : g < 2 ? 1 : g < 4 ? 2 : g < 9 ? 3 : g < 21 ? 4 : 5;
        const int i = v * ulen + u;
        const bool near = (u > 0 && nonzero[i - 1]) || (v > 0 && nonzero[i - ulen]);
        const int ctx = bucket + 6 * int(near);
        auto& state = states[ctx];
        const int sign = pr.l < pr.t ? -1 : pr.l > pr.t ? 1 : pr.t < pr.ul ? -1 : 1;
        const int bias = clampi(rnd(state.b, state.n), -step, step);
        const int p = clampi(pr.base + sign * bias, 0, mx);
        const size_t pos = adaptivePos(x, y, axis, u, v);
        const int want = enc ? sign * rnd(src[pos] - p, step) : 0;
        int k = 0;
        while (k < 7 && (state.n << k) < state.a) ++k;

        io.bucket = B_CBP;
        const int base = CX_ADAPT_RES + 16 * ctx;
        const bool present = io.bit(base, want != 0) != 0;
        const int z = present ? adaptiveRice(base, k, want) : 0;
        const int mag = abs(z);
        ck(mag <= maxMag);
        rec[pos] = clampi(p + sign * z * step, 0, mx);
        nonzero[i] = present;
        any |= present;
        state.a += mag;
        state.b += clampi(z * step, -2 * step, 2 * step);
        if (++state.n >= 32) {
          state.n = 16;
          state.a = (state.a + 1) / 2;
          state.b = rnd(state.b, 2);
        }
      }
    nz[mapIdx(W, x, y)] = uint8_t(any);
    return type;
  }
