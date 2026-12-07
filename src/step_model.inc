  struct StepPeer { StepGeom shape; int c0 = 0, c1 = 0; };
  struct StepPeers { std::array<StepPeer, 2> p{}; int count = 0; };

  static int stepOriginU(int axis, int x, int y) { return axis ? y : x; }
  static int stepOriginV(int axis, int x, int y) { return axis ? x : y; }
  static int stepHalf(int slope) { return 4 + (abs(slope) + 1) / 2; }

  static StepState stepState(const StepGeom& p, int x, int y, const std::array<int, 2>& c) {
    const int a = p.a + 8 * stepOriginV(p.axis, x, y) - p.slope * stepOriginU(p.axis, x, y);
    return {a, uint16_t(c[0]), uint16_t(c[1]), int8_t(p.slope), uint8_t(p.span), uint8_t(p.axis + 1)};
  }

  StepPeers stepPeers(int x, int y, int bw, int bh) const {
    StepPeers peers;
    if (stepModeMap.empty()) return peers;
    const auto probe = [&](int xx, int yy) {
      if (xx < 0 || yy < 0) return;
      const StepState& state = stepModeMap[mapIdx(W, xx, yy)];
      if (!state.axisPlusOne) return;
      StepGeom p;
      p.axis = state.axisPlusOne - 1;
      p.slope = state.slope;
      p.span = state.span;
      p.band = p.span != 0;
      p.a = state.globalA - 8 * stepOriginV(p.axis, x, y) + p.slope * stepOriginU(p.axis, x, y);
      const int len = p.axis ? bh : bw, other = p.axis ? bw : bh;
      if (p.a < -8 * len || p.a > 8 * (len + other) || (p.band && p.span > 8 * other)) return;
      // Reject a translated shape whose antialiasing interval cannot meet
      // any sample centre box. Test both edges independently for a band.
      const int s = p.slope * (len - 1), half = stepHalf(p.slope);
      const int lo = -p.a - max(0, s), hi = 8 * (other - 1) - p.a - min(0, s);
      const auto meets = [&](int a) { return lo <= a + half && hi >= a - half; };
      if (!meets(0) && !(p.band && meets(p.span))) return;
      p.valid = true;
      peers.p[peers.count++] = {p, state.c0, state.c1};
    };
    probe(x, y - 4);
    probe(x - 4, y);
    return peers;
  }

  static int stepSelectorCtx(int cls, int n) {
    return n ? CX_STEP_MODEL_ON + 2 * cls + n - 1 : CX_STEP_ON + cls;
  }

  int stepLevel(int color, int anchor) const {
    const int s = stepQuant();
    return clampi(rnd(I(color) - anchor, s), -anchor / s, (mx - anchor) / s);
  }

  // Additional encoder RNG-free proposals. In order: snapped neighbour
  // colours, then same shape with two colours refit on this component only.
  std::array<StepGeom, 4> stepCarryPicks(int x, int y, int bw, int bh, int dc, const StepPeers& peers) const {
    std::array<StepGeom, 4> picks{};
    for (int nb = 0; nb < peers.count; ++nb) {
      const auto& peer = peers.p[nb];
      StepGeom p = peer.shape;
      if (p.band && stepMode != 2) continue;
      const auto a = stepAnchors(x, y, bw, bh, dc, p);
      const int qcolor = stepQuant();
      const auto build = [&](int c0, int c1) {
        StepGeom v = p;
        v.l0 = stepLevel(c0, a[0]); v.l1 = stepLevel(c1, a[1]);
        v.valid = a[0] + qcolor * v.l0 != a[1] + qcolor * v.l1;
        return v;
      };
      picks[2 * nb] = build(peer.c0, peer.c1);
      // Least-squares two-level fit with the fixed Q8 mask. For at most 256
      // samples and 16-bit input, the centred products fit a signed 64 bits.
      const I n = bw * bh;
      I fsum = 0, ff = 0, sum = 0, fy = 0;
      for (int j = 0; j < bh; ++j) for (int i = 0; i < bw; ++i) {
        const int f = stepWeight(p, p.axis ? j : i, p.axis ? i : j);
        const int z = src[size_t(y + j) * W + x + i];
        fsum += f; ff += I(f) * f; sum += z; fy += I(f) * z;
      }
      const I det = n * ff - fsum * fsum;
      if (det < n * 512) continue;
      const I cov = n * fy - fsum * sum, den = n * det;
      const auto fit = [&](I z) { return rnd(min(I(mx) * den, max(I(0), z)), den); };
      const StepGeom refit = build(fit(sum * det - cov * fsum), fit(sum * det + cov * (256 * n - fsum)));
      if (refit.l0 != picks[2 * nb].l0 || refit.l1 != picks[2 * nb].l1) picks[2 * nb + 1] = refit;
    }
    return picks;
  }
