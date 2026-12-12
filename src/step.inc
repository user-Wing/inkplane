  // Two-color antialiased geometry, fitted to a single chroma component.
  // The decoder reads only the signaled geometry, causal chroma and residual.
  struct StepGeom {
    int axis = 0, a = 0, slope = 0, span = 0, l0 = 0, l1 = 0;
    bool band = false, valid = false;
  };

  bool stepExtent(int x, int y, int bw, int bh) const {
    const int side = max(bw, bh);
    return (side == 8 || side == 16) && x <= w - bw && y <= h - bh;
  }

  static int stepWeight(const StepGeom& p, int u, int v) {
    const int half = 4 + (abs(p.slope) + 1) / 2;
    const auto aa = [&](int pos) {
      static constexpr auto table = [] {
        std::array<std::array<int,17>,5> t{};
        for (int r=4; r<=8; ++r)
          for (int p=-8; p<=8; ++p)
            t[r-4][p+8] = p <= -r ? 0 : p >= r ? 256 : ((p+r)*256+r)/(2*r);
        return t;
      }();
      return table[half-4][clampi(pos,-8,8)+8];
    };
    const int pos = 8 * v - p.a - p.slope * u;
    return aa(pos) - (p.band ? aa(pos - p.span) : 0);
  }

  int stepQuant() const { return max(1, (q + 2) / 4); }

  std::array<int, 2> stepAnchors(int x, int y, int bw, int bh, int dc, const StepGeom& p) const {
    int sum[2]{}, count[2]{};
    auto add = [&](int i, int j) {
      const int f = stepWeight(p, p.axis ? j : i, p.axis ? i : j);
      if (f > 64 && f < 192) return;
      const int c = f >= 192;
      sum[c] += ref(x + i, y + j);
      ++count[c];
    };
    if (y) for (int i = 0; i < bw; ++i) add(i, -1);
    if (x) for (int j = 0; j < bh; ++j) add(-1, j);
    return {count[0] ? (sum[0] + count[0] / 2) / count[0] : dc,
            count[1] ? (sum[1] + count[1] / 2) / count[1] : dc};
  }

  int stepPhase(int x, int y, int axis, int other, int slope) const {
    int best = 0, start = 4 * (other - 1);
    if (!(axis ? y : x)) return start;
    const auto at = [&](int v) { return axis ? ref(x + v, y - 1) : ref(x - 1, y + v); };
    for (int v = 1; v < other; ++v) {
      const int mag = abs(at(v) - at(v - 1));
      if (mag > best) { best = mag; start = 8 * v - 4 + slope; }
    }
    return start;
  }

#include "step_model.inc"

  // Finite order-0 Exp-Golomb magnitude. Omit the final prefix zero if the
  // next group cannot be reached; reject unused remainders in the last group.
  static int stepUnsigned(AC& coder, int value, int limit, int base) {
    ck(limit >= 0 && limit <= 65535 && (!coder.enc || (value >= 0 && value <= limit)));
    const int a = coder.enc ? value + 1 : 1;
    int n = 0;
    while ((2 << n) <= limit + 1 && coder.bit(base + min(n, 6), a >= (2 << n))) ++n;
    const int decoded = (1 << n) - 1 + (n ? coder.fixed(base + 7, n, a) : 0);
    ck(decoded <= limit);
    return decoded;
  }

  static int stepSigned(AC& coder, int value, int lo, int hi, int base) {
    ck(lo <= hi && (!coder.enc || (lo <= value && value <= hi)));
    const int mag = stepUnsigned(coder, coder.enc ? abs(value) : 0, max(-lo, hi), base);
    const int written = mag && coder.bit(base + 23, value < 0) ? -mag : mag;
    ck(written >= lo && written <= hi);
    return written;
  }

  // The existing prefix grammar, but truncate the final group and omit
  // signs that are impossible after the magnitude is known.
  static int stepBoundedUnsigned(AC& coder,int value,int limit,int base) {
    const int a = coder.enc ? value + 1 : 1;
    int n = 0;
    while ((2 << n) <= limit + 1 && coder.bit(base + min(n,6),a >= (2 << n))) ++n;
    const int first = 1 << n, count = min(first,limit + 2 - first);
    if (count == 1) return first - 1;
    int width = 0;
    while ((1 << width) < count) ++width;
    const int shortCount = (1 << width)-count, valueInGroup = a-first;
    if (coder.enc) {
      if (valueInGroup < shortCount) coder.fixed(base+7,width-1,valueInGroup);
      else coder.fixed(base+7,width,valueInGroup+shortCount);
      return value;
    }
    const int prefix = coder.fixed(base+7,width-1);
    const int index = prefix < shortCount ? prefix : 2*prefix+coder.bit(base+7+width-1)-shortCount;
    return first + index - 1;
  }
  static int stepBoundedSigned(AC& coder,int value,int lo,int hi,int base) {
    const int mag = stepBoundedUnsigned(coder,abs(value),max(-lo,hi),base);
    if (!mag) return 0;
    if (mag > hi) return -mag;
    if (mag > -lo) return mag;
    return coder.bit(base+23,value<0) ? -mag : mag;
  }

  // A zero-centred finite interval, with the impossible part of the
  // negative or positive tail removed. Contexts use only decoded shape.
  static int stepRank(AC& coder,int delta,int lo,int hi,int base,uint32_t hint) {
    ck(lo<=0 && hi>=0 && (!coder.enc || (delta>=lo && delta<=hi)));
    const int m=min(-lo,hi),limit=hi-lo;
    const int ab=abs(delta),rank=!delta?0:ab<=m?2*ab-int(delta>0):m+ab;
    const int a=coder.enc ? rank+1 : 1;
    int n=0;
    while ((2<<n)<=limit+1 && coder.richBit(base+min(n,6),a>=(2<<n),hint)) ++n;
    const int first=1<<n,count=min(first,limit+2-first);
    int v=0;
    if (count>1) {
      int width=0;while ((1<<width)<count) ++width;
      const int cut=(1<<width)-count;
      const int encVal=a-first<cut?a-first:a-first+cut;
      const int prefix=coder.richFixed(base+7,width-1,encVal>>int(a-first>=cut),hint);
      v=prefix<cut?prefix:2*prefix+coder.richBit(base+6+width,encVal&1,hint)-cut;
    }
    const int k=first-1+v;
    ck(k>=0 && k<=limit);
    return !k?0:k<=2*m?(k&1)?(k+1)/2:-k/2:hi>=-lo?k-m:m-k;
  }

  struct StepRecord { StepGeom shape; std::array<int,2> color; };
  StepRecord stepParameters(AC& coder, int x, int y, int bw, int bh, int dc, int cls,
                            StepGeom p, const StepPeers& peers, bool model) const {
    NtPhaseScope ntGeometry(coder.ntTrace, ntStepGeom);
    coder.bucket = B_GEOM;
    const StepPeer* ref = nullptr;
    if (model && peers.count) {
      const auto& first = peers.p[0].shape;
      p.band = first.band ^ (coder.bit(CX_STEP_MODEL_BAND + 2 * cls + first.band, p.band != first.band) != 0);
      p.axis = first.axis ^ coder.bit(CX_STEP_MODEL_AXIS + 2 * p.band + (p.band == first.band), p.axis ^ first.axis);
      for (int i = 0; i < peers.count; ++i) {
        const auto& peer = peers.p[i];
        if (p.band == peer.shape.band && p.axis == peer.shape.axis) { ref = &peer; break; }
      }
    } else {
      p.band = coder.bit(CX_STEP_BAND + cls, p.band) != 0;
      p.axis = coder.bit(CX_STEP_AXIS + int(p.band), p.axis);
    }
    const int start = ref ? CX_STEP_MODEL_PARAM : CX_STEP_PARAM;
    const int stepMode=coder.stepSyntax;
    const bool bounded = stepMode || (coder.xSyntax & X_LINECODE);
    const auto equal = [&] { return ref && p.slope == ref->shape.slope && p.a == ref->shape.a && p.span == ref->shape.span; };
    auto delta = [&](int value, int prediction, int lo, int hi, int group) {
      const int ctx=start+24*group;
      if (stepMode==2) {
        prediction=clampi(prediction,lo,hi);
        const uint32_t hint=1u+p.axis+2u*(cls+4u*(int(p.band)+2u*(int(peers.count==2)+2u*int(group==4 && p.l0!=0))));
        return prediction+stepRank(coder,value-prediction,lo-prediction,hi-prediction,ctx,hint);
      }
      return prediction + (bounded ? stepBoundedSigned : stepSigned)(coder, value-prediction,
          lo-prediction, hi-prediction, ctx);
    };
    const bool repeat = ((coder.xSyntax & X_REPEAT) || stepMode) && ref && ntTagged(coder.ntTrace,ntStepRepeat,[&] {
      return coder.bit(CX_X_REPEAT+2*cls+p.band,equal());
    });
    if (repeat) {
      p.slope = ref->shape.slope; p.a = ref->shape.a; p.span = ref->shape.span;
    } else {
      p.slope = delta(p.slope, ref ? ref->shape.slope : 0, -8, 8, 0);
      const int len = p.axis ? bh : bw, other = p.axis ? bw : bh;
      const int base = ref ? ref->shape.a : stepPhase(x, y, p.axis, other, p.slope);
      p.a = delta(p.a, base, -8 * len, 8 * (len + other), 1);
      p.span = !p.band ? 0 : ref ? delta(p.span, ref->shape.span, 4, 8 * other, 2)
          : 4 + (bounded ? stepBoundedUnsigned : stepUnsigned)(coder, p.span-4, 8*other-4, start+48);
    }
    if (coder.ntTrace) {
      coder.ntTrace->stepMatched[cls] += ref != nullptr;
      coder.ntTrace->stepEqual[cls] += equal();
    }
    const auto a = stepAnchors(x, y, bw, bh, dc, p);
    const int s = stepQuant();
    NtPhaseScope ntColors(coder.ntTrace, ntStepColors);
    const int cPred0=ref?stepLevel(ref->c0,a[0]):0, cPred1=ref?stepLevel(ref->c1,a[1]):0;
    p.l0 = delta(p.l0,cPred0,-a[0] / s,(mx-a[0]) / s,3);
    const int joint=stepMode==2?clampi(rnd(p.l0-cPred0,2),-2,2):0;
    p.l1 = delta(p.l1,cPred1+joint,-a[1] / s,(mx-a[1]) / s,4);
    const int c0 = a[0] + s * p.l0, c1 = a[1] + s * p.l1;
    ck(c0 != c1);
    return {p, {c0, c1}};
  }

  StepState stepCodedLeaf(int x, int y, int bw, int bh, int dc, int cls, const StepGeom& p, const StepPeers& peers, bool lift) {
    const double prior = rectDiag ? io.cost[B_GEOM] : 0.0;
    AC* dest = io.mirror;
    // Only a step-model switch changes the number and meaning of parameter
    // bits. Mirror other commands normally; this one re-emits the record.
    const bool reemit=stepMirrorTools || (dest && dest->stepSyntax!=io.stepSyntax);
    if (reemit) io.mirror = nullptr;
    const StepRecord record = stepParameters(io, x, y, bw, bh, dc, cls, p, peers, railTools & T_STEP_MODEL);
    io.mirror = dest;
    if (reemit) {
      ck(dest);
      const auto mirror = stepParameters(*dest, x, y, bw, bh, dc, cls, record.shape, peers,
                                         (stepMirrorTools?stepMirrorTools:railTools) & T_STEP_MODEL);
      ck(mirror.color == record.color);
    }
    if (rectDiag) stepParameterBits += io.cost[B_GEOM] - prior;
    const auto& g = record.shape;
    const int slot = (bw != bh) ? 3 : 0;
    ++stepCounts[slot + 1];
    stepCounts[slot + 2] += g.band;
    int pr[16 * 16];
    for (int j = 0; j < bh; ++j)
      for (int i = 0; i < bw; ++i) {
        const int f = stepWeight(g, g.axis ? j : i, g.axis ? i : j);
        pr[j * bw + i] = ((256 - f) * record.color[0] + f * record.color[1] + 128) / 256;
      }
    int map[256];
    const bool incoming=g.axis ? y>0 : x>0;
    if (stepLift && incoming) {
      io.bucket=B_GEOM;
      lift=ntTagged(io.ntTrace,ntStepLift,[&] {return io.bit(CX_X_REPEAT+2*cls+g.band,lift);})!=0;
    } else lift=false;
    if (lift) {
      if (io.ntTrace) ++io.ntTrace->stepLiftUsed[cls];
      // Track the incoming line in Q3, lift the causal boundary error
      // into the first four samples and permute the residual along the line.
      railMap(bw,bh,1-g.axis,g.slope,map);
      const int extent=g.axis ? bw : bh;
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
        const int u=g.axis ? j : i, v=g.axis ? i : j;
        if (u>=4) continue;
        const int k=v-rnd(I(g.slope)*(u+1),8);
        if (k<0 || k>=extent) continue;
        const int f=stepWeight(g,-1,k);
        const int base=((256-f)*record.color[0]+f*record.color[1]+128)/256;
        const int delta=ref(x+(g.axis?k:-1),y+(g.axis?-1:k))-base;
        int& z=pr[j*bw+i];
        z=clampi(z+rnd(I(clampi(delta,-q,q))*(4-u),5),0,mx);
      }
    }
    NtFamilyScope ntMode(io.ntTrace, g.band ? ntBand : ntStep);
    codeLeaf(x, y, bw, bh, 0, pr, lift ? map : nullptr, true);
    return stepState(g, x, y, record.color);
  }

#include "cached_fit.inc"
#include "step_fit.inc"
#include "step_refine.inc"

  void stepLeaf(int x, int y, int bw, int bh, int dc, int fallback) {
    const int rect = bw != bh, cls = 2 * rect + (max(bw, bh) == 16);
    const StepPeers peers = stepPeers(x, y, bw, bh);
    const int ctx = stepSelectorCtx(cls, (railTools & T_STEP_MODEL) ? peers.count : 0);
    const int mirrorCtx = stepMirrorTools ? stepSelectorCtx(cls, (stepMirrorTools & T_STEP_MODEL) ? peers.count : 0) : -1;
    auto emit = [&](const StepGeom& p,bool lift=false) {
      ++stepCounts[3 * rect];
      io.bucket = B_GEOM;
      const double prior = rectDiag ? io.cost[B_GEOM] : 0.0;
      const bool use = ntTagged(io.ntTrace, ntStepUse, [&] { return io.bit(ctx, p.valid, mirrorCtx); }) != 0;
      if (rectDiag) stepControlBits += io.cost[B_GEOM] - prior;
      if (io.ntTrace) {
        ++io.ntTrace->stepEligible[cls];
        io.ntTrace->stepWithPeer[cls] += peers.count != 0;
        io.ntTrace->stepSelected[cls] += use;
      }
      if (!use) railLeaf(x, y, bw, bh, dc, fallback);
      else {
        const StepState mode = stepCodedLeaf(x, y, bw, bh, dc, cls, p, peers, lift);
        leafHistory(x, y, bw, bh, fallback, 0, &mode);
      }
    };
    if (lineBonus == -256 || !(enc && stepMode && (rd || partRd || pixelRdoq))) { emit({}); return; }
    std::array<StepGeom,4> picks{};
    if (!omitStep(x,y,bw,bh)) {
      ++stepFits;
      if (profile && (stepFits % 64) == 0) {
        const auto start = FrameClock::now();
        picks = stepProposals(x,y,bw,bh,dc);
        fitSampleMs += msSince(start);
        ++fitSamples;
      } else {
        picks = stepProposals(x,y,bw,bh,dc);
      }
    }
    const auto carry = searchStepCarry ? stepCarryPicks(x, y, bw, bh, dc, peers) : std::array<StepGeom,4>{};
    const auto available = [](const auto& a) {
      return std::any_of(a.begin(), a.end(), [](const StepGeom& p) { return p.valid; });
    };
    if (!available(picks) && !available(carry)) {
      emit({});
      return;
    }
    auto& entry = stepTrials.entry;
    auto& winner = stepTrials.winner;
    entry.p = winner.p = this;
    entry.snapshot(x, y, bw, true, SIZE_MAX, bh);
    const double prior = io.rdBits();
    emit({});
    double best = rdObjective(blockSse(x, y, bw, bh), io.rdBits() - prior);
    winner.snapshot(x, y, bw, true, entry.state.pos / 8, bh);
    const auto trial = [&](const StepGeom& p) {
      if (!p.valid) return;
      const int extra=stepLift && (p.axis ? y>0 : x>0);
      for (int k=0;k<=extra;++k) {
        entry.restore(x, y, bw);
        emit(p,k!=0);
        const double j = rdObjective(blockSse(x, y, bw, bh), io.rdBits() - prior - lineBonus);
        if (j < best) {
          best = j;
          winner.snapshot(x, y, bw, true, entry.state.pos / 8, bh);
        }
      }
    };
    for (const StepGeom& p : picks) trial(p);
    for (const StepGeom& p : carry) trial(p);
    if (extendStep && peers.count) {
      // Keep the causal tuple as a candidate. Refit only its Q3 offset,
      // end slope and width neighbours, paying the existing delta syntax.
      std::array<StepGeom,4> seeds{};
      for (int k=0;k<peers.count;++k) seeds[k]=peers.p[k].shape;
      for (const auto& p:refineSteps(x,y,bw,bh,dc,seeds)) trial(p);
    }
    if (refineLine) for (const auto& p : refineSteps(x,y,bw,bh,dc,picks)) trial(p);
    winner.restore(x, y, bw);
  }
