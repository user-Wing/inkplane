  // Encoder proposals for IP10C-style two-level geometry. Fitting reads this
  // component's unmodified source; syntax and actual rate trials live in Pic.
  std::array<StepGeom, 4> stepProposals(int x, int y, int bw, int bh, int dc) const {
    std::array<StepGeom, 4> answer{};
    const int side = std::max(bw, bh);
    if (!enc || stepMode < 1 || bw < 4 || bh < 4 || side < 8 || side > 16 ||
        x < 0 || y < 0 || x > w - bw || y > h - bh) return answer;
    if(screen>=6 && (ties&256) && bank && bw==bh){
      if(!hint(x,y,bw))return answer;
      auto& seed=reinterpret_cast<const pipe2::EdgeSeed*>(bank+pipe2::records)[pipe2::slot(ox+x,oy+y,bw)];
      if(seed.highAxis){
        StepGeom p;
        p.axis=(seed.highAxis>>10)-1;p.a=seed.a;p.slope=seed.slope;
        p.span=seed.span;p.band=p.span!=0;
        auto anchors=stepAnchors(x,y,bw,bh,dc,p);
        p.l0=stepLevel(seed.low,anchors[0]);
        p.l1=stepLevel(seed.highAxis&1023,anchors[1]);
        p.valid=anchors[0]+p.l0*stepQuant()!=anchors[1]+p.l1*stepQuant();
        answer[2*int(p.band)+p.axis]=p;
        ++fineLookups;fineCandidates+=p.valid;
      }
      return answer;
    }
    if (fineFrame) {
      ++fineLookups;
      for (int slot=0;slot<(fineFrame->singleLine ? 1 : 2);++slot) {
      const auto& line=fineFrame->lineAt(finePlane,gpuX+x,gpuY+y,bw,bh,slot!=0);
      if (line.levels) {
        StepGeom p;
        p.axis = line.axis(); p.a = line.intercept(); p.slope = line.slope();
        p.span = line.span(); p.band = p.span != 0;
        const auto anchors = stepAnchors(x,y,bw,bh,dc,p);
        p.l0 = stepLevel(line.levels & 1023, anchors[0]);
        p.l1 = stepLevel(line.levels >> 10, anchors[1]);
        p.valid = anchors[0] + p.l0*stepQuant() != anchors[1] + p.l1*stepQuant();
        answer[2*int(p.band) + p.axis] = p;
        fineCandidates += p.valid;
      }
      }
      return answer;
    }
    if (gpuSource) {
      const auto* cached = gpuSource->stepAt(gpuX + x, gpuY + y, bw, bh);
      if (cached) {
        ++gpuStepHits;
        return cachedStepProposals(x, y, bw, bh, dc, cached);
      }
    }
    const bool tryBand = stepMode == 2;
    const int unit = 1 << (d - 8);
    const int qs = stepQuant();
    const int minGrad = std::max(3 * unit, (qs + 1) / 2);
    const int maxGrad = 128 * unit;
    const int stride = side >= 16 ? 2 : 1;

    struct Moments {
      int count = 0;
      I weight = 0, u = 0, z = 0, uu = 0, uz = 0, width = 0;
      void add(int t, int pos, int span, int g) {
        ++count;
        weight += g;
        u += I(g) * t;
        z += I(g) * pos;
        uu += I(g) * t * t;
        uz += I(g) * t * pos;
        width += I(g) * span;
      }
    };
    struct Scored { StepGeom p{}; I sse = INT64_MAX; };

    for (int axis = 0; axis < 2; ++axis) {
      const int len = axis ? bh : bw;
      const int other = axis ? bw : bh;
      const int minColumns = std::max(2, (len + 3) / 4);
      int samples[16 * 16];
      for (int v = 0; v < other; ++v)
        for (int u = 0; u < len; ++u)
          samples[v * len + u] = src[size_t(y + (axis ? u : v)) * W + x + (axis ? v : u)];

      Moments fit[2][2];  // [step / band][polarity of entry edge]
      for (int u = 0; u < len; ++u) {
        int g[16]{};
        for (int v = 1; v < other; ++v) g[v] = samples[v * len + u] - samples[(v - 1) * len + u];
        auto edgePos = [&](int at, int sign) {
          const int before = std::max(0, sign * g[at - 1]);
          const int after = at + 1 < other ? std::max(0, sign * g[at + 1]) : 0;
          // Locate the crossing between two samples, refined by same-polarity
          // adjacent gradients without leaving that one-pixel interval.
          return 8 * at - 4 + clampi(rnd(8 * (after - before), sign * g[at] + before + after), -4, 4);
        };
        for (int polarity = 0; polarity < 2; ++polarity) {
          const int sign = polarity == 0 ? 1 : -1;
          int peak = 0, peakMag = minGrad - 1;
          for (int v = 1; v < other; ++v) {
            const int mag = sign * g[v];
            if (mag > peakMag) { peak = v; peakMag = mag; }
          }
          if (peak) fit[0][polarity].add(u, edgePos(peak, sign), 0, std::min(peakMag, maxGrad));
          if (!tryBand || !peak) continue;

          // A band needs two opposite transitions on the same trace. Prefer
          // strong paired edges rather than letting one large jump dominate.
          int entry = 0, exit = 0, pairStrength = 0, best = 0;
          for (int v0 = 1; v0 + 1 < other; ++v0) {
            const int a = sign * g[v0];
            if (a < minGrad) continue;
            for (int v1 = v0 + 1; v1 < other; ++v1) {
              const int b = -sign * g[v1];
              if (b < minGrad) continue;
              const int low = std::min(a, b), high = std::max(a, b);
              const int score = 4 * low + std::min(2 * low, high);
              if (score > best) { best = score; entry = v0; exit = v1; pairStrength = low; }
            }
          }
          if (entry) {
            const int z0 = edgePos(entry, sign), z1 = edgePos(exit, -sign);
            const int span = clampi(z1 - z0, 4, 8 * other);
            fit[1][polarity].add(u, (z0 + z1 + 1) / 2, span, std::min(pairStrength, maxGrad));
          }
        }
      }

      auto scoreShape = [&](StepGeom p, int skip) -> Scored {
        // y = A + f*(B-A)/256, f in [0,256]. Form centered normal
        // equations before multiplying by color sums. For <=256 samples,
        // 16-bit colors and Q8 weights all intermediates fit signed I.
        I n = 0, fsum = 0, ff = 0, sum = 0, fy = 0;
        int weights[16 * 16];
        for (int v = 0; v < other; v += skip)
          for (int u = 0; u < len; u += skip) {
            const int id = v * len + u;
            const int f = stepWeight(p, u, v), z = samples[id];
            weights[id] = f;
            ++n;
            fsum += f;
            ff += I(f) * f;
            sum += z;
            fy += I(f) * z;
          }
        const I det = n * ff - fsum * fsum;
        if (det < n * 512) return {};  // neither a constant nor a nearly absent side
        const I cov = n * fy - fsum * sum;
        const I den = n * det;
        auto fitLevel = [&](I num) {
          return rnd(std::min(I(mx) * den, std::max(I(0), num)), den);
        };
        const int a = fitLevel(sum * det - cov * fsum);
        const int b = fitLevel(sum * det + cov * (256 * n - fsum));
        const auto anchor = stepAnchors(x, y, bw, bh, dc, p);
        auto delta = [&](int level, int base) {
          return clampi(rnd(I(level) - base, qs), -base / qs, (mx - base) / qs);
        };
        p.l0 = delta(a, anchor[0]);
        p.l1 = delta(b, anchor[1]);
        const int aQuant = anchor[0] + p.l0 * qs, bQuant = anchor[1] + p.l1 * qs;
        if (aQuant == bQuant) return {};
        p.valid = true;
        I sse = 0;
        for (int v = 0; v < other; v += skip)
          for (int u = 0; u < len; u += skip) {
            const int id = v * len + u, f = weights[id];
            const int pred = ((256 - f) * aQuant + f * bQuant + 128) / 256;
            const I e = samples[id] - pred;
            sse += e * e;
          }
        return {p, sse};
      };

      for (int kind = 0; kind < (tryBand ? 2 : 1); ++kind) {
        Scored best;
        auto keep = [&](const Scored& c) { if (c.sse < best.sse) best = c; };
        for (const Moments& m : fit[kind]) {
          if (m.count < minColumns) continue;
          const I det = m.weight * m.uu - m.u * m.u;
          if (det <= 0) continue;
          const int seedSlope = clampi(rnd(m.weight * m.uz - m.u * m.z, det), -8, 8);
          const int seedSpan = kind ? clampi(rnd(m.width, m.weight), 4, 8 * other) : 0;
          const auto make = [&](int slope, int bias, int span) {
            StepGeom p;
            p.axis = axis;
            p.band = kind != 0;
            p.slope = slope;
            // The regression locates the band center; syntax places a at
            // the first edge so each candidate span shifts that origin.
            const int start = rnd(m.z - slope * m.u, m.weight) - (span + 1) / 2;
            p.a = clampi(start + bias, -8 * len, 8 * (len + other));
            p.span = span;
            return p;
          };
          // Always score the seed in full (a thin band can fall between
          // subsampled lines). Keep three distinct sampled neighbors for a
          // final all-pixel refit, including recalculation of quantized levels.
          const auto seed = make(seedSlope, 0, seedSpan);
          keep(scoreShape(seed, 1));
          std::array<Scored, 3> neighbors{};
          const auto test = [&](StepGeom p) {
            auto same = [&](const StepGeom& k) {
              return p.a == k.a && p.slope == k.slope && p.span == k.span;
            };
            if (same(seed)) return;
            if (stride == 1) { keep(scoreShape(p, 1)); return; }
            for (const auto& c : neighbors) if (c.p.valid && same(c.p)) return;
            Scored c = scoreShape(p, stride);
            for (auto& k : neighbors) {
              if (c.sse < k.sse) std::swap(c, k);
            }
          };
          for (int ds : {0, -1, 1}) {
            const int slope = seedSlope + ds;
            if (slope < -8 || slope > 8) continue;
            for (int da : {0, -3, 3}) test(make(slope, da, seedSpan));
          }
          if (kind) for (int dw : {-3, 3})
            test(make(seedSlope, 0, clampi(seedSpan + dw, 4, 8 * other)));
          if (abs(seedSlope) > 2) test(make(0, 0, seedSpan));
          for (const auto& c : neighbors) if (c.p.valid) keep(scoreShape(c.p, 1));
        }
        answer[2 * kind + axis] = best.p;
      }
    }
    return answer;
  }
