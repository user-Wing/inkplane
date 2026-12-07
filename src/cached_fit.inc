  const GpuPlane* gpuSource = nullptr;
  int gpuX = 0, gpuY = 0;
  mutable size_t gpuStepHits = 0, gpuPrefixHits = 0;
  size_t gpuDctHits = 0;

  I stripeStepError(int x, int y, int bw, int bh, const StepGeom& p, int skip, int a, int b, I squares) const {
    const int len = p.axis ? bh : bw, other = p.axis ? bw : bh;
    const int radius = 4 + (abs(p.slope) + 1) / 2;
    const int extent = other / skip, period = 8 * skip;
    const int major = p.axis ? gpuX + x : gpuY + y;
    const int minor = p.axis ? gpuY + y : gpuX + x;
    I error = squares;
    const auto cut = [&](int t) { return clampi((t >= 0 ? t + period - 1 : t) / period, 0, extent); };
    for (int u = 0; u < len; u += skip) {
      const auto plateau = [&](int from, int to, int prediction) {
        if (from == to) return;
        const int sum = gpuSource->stripeSum(p.axis, minor + u, major + from * skip, to - from, skip);
        error += I(prediction) * (prediction * (to - from) - 2 * sum);
      };
      const auto edge = [&](int from, int to) {
        for (int n = from; n < to; ++n) {
          const int v = n * skip;
          const int f = stepWeight(p, u, v);
          const int prediction = ((256 - f) * a + f * b + 128) / 256;
          const int z = src[size_t(y + (p.axis ? u : v)) * W + x + (p.axis ? v : u)];
          error += I(prediction) * (prediction - 2 * z);
        }
      };
      const int center = p.a + p.slope * u;
      const int start = cut(center - radius), end = cut(center + radius);
      plateau(0, start, a);
      if (!p.band) {
        edge(start, end);
        plateau(end, extent, b);
      } else {
        const int second = cut(center + p.span - radius), last = cut(center + p.span + radius);
        if (end > second) edge(start, last);
        else {
          edge(start, end);
          plateau(end, second, b);
          edge(second, last);
        }
        plateau(last, extent, a);
      }
    }
    ++gpuPrefixHits;
    return error;
  }

  std::array<StepGeom, 4> cachedStepProposals(int x, int y, int bw, int bh, int dc,
                                              const GpuStepSeed* records) const {
    struct Scored { StepGeom p{}; I cost = INT64_MAX; int slot = 0; };
    std::array<StepGeom, 4> answer{};
    const int stride = std::max(bw, bh) >= 16 ? 2 : 1;
    const int qs = stepQuant();
    I squares[] = {-1, -1};
    for (int axis = 0; axis < 2; ++axis) {
      const int len = axis ? bh : bw, other = axis ? bw : bh;
      for (int kind = 0; kind < stepMode; ++kind) {
        Scored best;
        for (int polarity = 0; polarity < 2; ++polarity) {
          const auto& r = records[2 * (axis * stepMode + kind) + polarity];
          if (!r.weight) continue;
          auto shape = [&](int slot) {
            StepGeom p;
            p.axis = axis;
            p.band = kind != 0;
            p.slope = r.slope;
            p.span = r.span;
            int bias = 0;
            if (slot >= 1 && slot <= 9) {
              constexpr int offsets[] = {0, -1, 1};
              p.slope += offsets[(slot - 1) / 3];
              bias = 3 * offsets[(slot - 1) % 3];
            } else if (slot == 10 || slot == 11) {
              p.span = clampi(p.span + (slot == 10 ? -3 : 3), 4, 8 * other);
            } else if (slot == 12) p.slope = 0;
            const int start = rnd(r.z - p.slope * r.u, r.weight) - (p.span + 1) / 2;
            p.a = clampi(start + bias, -8 * len, 8 * (len + other));
            return p;
          };
          auto score = [&](StepGeom p, int slot, int skip) -> Scored {
            const uint32_t f = r.levels[2 * slot + skip - 1];
            if (f == UINT32_MAX) return {};
            const auto anchor = stepAnchors(x, y, bw, bh, dc, p);
            const auto delta = [&](int level, int base) {
              return clampi(rnd(level - base, qs), -base / qs, (mx - base) / qs);
            };
            p.l0 = delta(f & 0xffffu, anchor[0]);
            p.l1 = delta(f >> 16, anchor[1]);
            const int a = anchor[0] + p.l0 * qs, b = anchor[1] + p.l1 * qs;
            if (a == b) return {};
            p.valid = true;
            if (gpuSource->prefix && other >= 16) {
              I& sq = squares[skip - 1];
              if (sq < 0) {
                sq = 0;
                for (int j = 0; j < bh; j += skip)
                  for (int i = 0; i < bw; i += skip) {
                    const I z = src[size_t(y + j) * W + x + i];
                    sq += z * z;
                  }
              }
              return {p, stripeStepError(x, y, bw, bh, p, skip, a, b, sq), slot};
            }
            I err = 0;
            for (int v = 0; v < other; v += skip) {
              for (int u = 0; u < len; u += skip) {
                const int f = stepWeight(p, u, v);
                const int z = src[size_t(y + (axis ? u : v)) * W + x + (axis ? v : u)];
                const int diff = z - ((256 - f) * a + f * b + 128) / 256;
                err += I(diff) * diff;
              }
            }
            return {p, err, slot};
          };
          auto keep = [&](const Scored& a) { if (a.cost < best.cost) best = a; };
          const auto seed = shape(0);
          keep(score(seed, 0, 1));
          std::array<Scored, 3> neighbors{};
          for (int slot = 1; slot < gpuStepOptions; ++slot) {
            if (r.levels[2 * slot + stride - 1] == UINT32_MAX) continue;
            const auto p = shape(slot);
            const auto same = [&](const StepGeom& q) { return p.a == q.a && p.slope == q.slope && p.span == q.span; };
            if (same(seed)) continue;
            if (stride == 1) { keep(score(p, slot, 1)); continue; }
            if (std::any_of(neighbors.begin(), neighbors.end(), [&](const Scored& a) { return a.p.valid && same(a.p); })) continue;
            auto s = score(p, slot, stride);
            for (auto& a : neighbors) if (s.cost < a.cost) std::swap(a, s);
          }
          for (const auto& a : neighbors) if (a.p.valid) keep(score(a.p, a.slot, 1));
        }
        answer[2 * kind + axis] = best.p;
      }
    }
    return answer;
  }

  bool cachedSourceDct(int x, int y, int bw, int bh, int type, const int* pr, const int* residualMap,
                       const int* qs, int* co, I* unrounded) {
    if (!gpuSource || type != 0 || residualMap || x + bw > w || y + bh > h) return false;
    const auto* source = gpuSource->dctAt(gpuX + x, gpuY + y, bw, bh);
    if (!source) return false;

    // Linearity only applies before the common quantizer. Factor the live
    // predictor when all rows match or when each row has a single value.
    bool sameRows = true;
    for (int j = 1; j < bh && sameRows; ++j)
      sameRows = memcmp(pr, pr + j * bw, sizeof(int) * bw) == 0;
    int column[32];
    if (!sameRows) {
      for (int j = 0; j < bh; ++j) {
        column[j] = pr[j * bw];
        for (int i = 1; i < bw; ++i) if (pr[j * bw + i] != column[j]) return false;
      }
    }
    const int *horizontal, *vertical, *unused;
    txMats(bw, 0, &horizontal, &unused);
    txMats(bh, 0, &vertical, &unused);
    static const auto dc = [] {
      std::array<std::array<int, 32>, 4> sum{};
      for (int n : {4, 8, 16, 32}) {
        const int *m, *unused;
        txMats(n, 0, &m, &unused);
        for (int k = 0; k < n; ++k)
          for (int i = 0; i < n; ++i) sum[gpuSizeIndex(n)][k] += m[k * n + i];
      }
      return sum;
    }();
    int hAxis[32], vAxis[32];
    for (int u = 0; u < bw; ++u)
      hAxis[u] = sameRows ? dotDct10(horizontal + u * bw, pr, bw) : dc[gpuSizeIndex(bw)][u];
    for (int v = 0; v < bh; ++v)
      vAxis[v] = sameRows ? dc[gpuSizeIndex(bh)][v] : dotDct10(vertical + v * bh, column, bh);
    for (int j = 0; j < bh; ++j) {
      for (int i = 0; i < bw; ++i) {
        const int k = j * bw + i;
        const I a = I(source[k]) - I(hAxis[i]) * vAxis[j];
        if (unrounded) unrounded[k] = a;
        co[k] = rnd(a, I(IPC1_NORM) * qs[k]);
      }
    }
    ++gpuDctHits;
    return true;
  }
