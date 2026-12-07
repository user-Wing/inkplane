  int residualSearch = 0;  // 1: scalar trellis, 2: dependent trellis
  bool idtxOnly = false;

  bool dependentLeaf(int bw, int bh, int type) const {
    return residualSearch == 2 && type == 0 && max(bw,bh) <= 8;
  }

  // Eight-state recurrence from the AV2 v1 quantizer. IPC1 retains its own
  // integer steps, coefficient symbols, transform, and scan.
  static int nextQuantState(int state, int magnitude) {
    return (state >> 1) ^ (state & 4) ^ (((state ^ magnitude) & 1) << 2);
  }

  static I latticeMagnitude(int state, int m, int step) {
    return m ? ((I(2) * m - int((state & 2) != 0)) * step + 1) / 2 : 0;
  }

  void latticeRound(int* co, int n, const int* qs, const I* target, const uint16_t* scan, int bias) const {
    int state = 0;
    for (int k = n - 1; k >= 0; --k) {
      const int i = scan[k];
      const I step = I(IPC1_NORM) * qs[i];
      const I shift = (state & 2) ? step / 2 : 0;
      const int level = int((abs(target[i]) + shift + bias * (step / 4)) / step);
      co[i] = target[i] < 0 ? -level : level;
      state = nextQuantState(state,level);  // zero in the start state leaves it unchanged
    }
  }

  template<bool dependent>
  bool trellisProposal(int bw, int bh, int g, const int* qs, const I* target,
                       const uint16_t* scan, int* proposal) const {
    const int n = bw * bh, s = sizeCls(max(bw,bh));
    int first = n - 1;
    while (first >= 0 && abs(target[scan[first]]) * 4 < I(IPC1_NORM) * qs[scan[first]]) --first;
    if (first < 1) return false;

    // Pre-state probability prices are a proposal model. pixelQuant replays
    // the finalists with the real adaptive coder and clipped pixel SSE.
    static const auto costs = [] {
      array<float,4096> a{};
      for (int i = 1; i < 4096; ++i) a[i] = float(12.0 - std::log2(double(i)));
      return a;
    }();
    const auto price = [&](int ctx, bool value) {
      return costs[value ? 4096 - io.p[ctx] : io.p[ctx]];
    };
    const auto startBits = [&](int k) {
      const int end = k + 1;
      const int maxGroup = 4 + 2 * s - (bw != bh);
      float bits = price(cxCbp(g,s),true) - price(cxCbp(g,s),false);
      int group = 0;
      for (; group < maxGroup; ++group) {
        const bool more = end >= (2 << group);
        bits += price(CX_REV_EOB_PREFIX + 10*s + group,more);
        if (!more) break;
      }
      if (group < maxGroup)
        for (int j = 0; j < group; ++j)
          bits += price(CX_REV_EOB_LOW + 10*s + j,((end >> (group-1-j)) & 1) != 0);
      return bits;
    };
    const auto levelBits = [&](int ctx, int band, int level) {
      float bits = price(ctx+1,level>1);
      if (level == 1) return bits;
      bits += price(ctx+2,level>2);
      if (level == 2) return bits;
      const int m = level - 2;
      int lg = 0;
      for (int r=m; r>1; r>>=1) bits += price(cxLevel(band,lg++),true);
      bits += price(cxLevel(band,lg),false);
      for (int j=0; j<lg; ++j) bits += price(cxLow(band)+j,((m >> (lg-1-j)) & 1) != 0);
      return bits;
    };

    struct Path {
      float score = HUGE_VALF;
      array<uint64_t,2> clipped{};
      int level = 0, predecessor = -1;
      int tap(int pos) const {
        return pos < 0 ? 0 : int((clipped[pos/32] >> (2*(pos%32))) & 3);
      }
    };
    struct Choice { int level, predecessor; };
    constexpr int states = dependent ? 8 : 1;
    array<array<Choice,states>,64> back;
    array<Path,states> previous{};
    const int delta = (flags & F_NEAR_COEFF) ? 1 : 2;
    const float lambda = float(q * double(q) * (rdLambdaQ8 / 256.0));
    for (int k = first; k >= 0; --k) {
      array<Path,states> next{};
      const int i=scan[k], u=i%bw, v=i/bw, diag=u+v;
      const int band=diag<=3 ? diag : diag<=5 ? 4 : diag<=8 ? 5 : diag<=12 ? 6 : 7;
      const int base=CX_REV_BASE+band*15;
      const int a=u+delta<bw ? i+delta : -1, b=v+delta<bh ? i+delta*bw : -1;
      const int c=u+1<bw && v+1<bh ? i+bw+1 : -1;
      const float magnitude=float(abs(target[i]))/IPC1_NORM;
      const float ratio=magnitude/float(qs[i]);
      const float signBits=price(cxSign(i),target[i]<0);
      const auto expand = [&](const Path& curr, int st, int from, bool starting) {
        const int ctx=base+3*min(4,curr.tap(a)+curr.tap(b)+curr.tap(c));
        const float center=ratio+(dependent && (st&2) ? .5f : 0.f);
        const int nearest=int(center+.5f);
        const int other=nearest+(center<nearest ? -1 : 1);
        const int candidates[]={0,nearest,other};
        for (int j=0; j<3; ++j) {
          const int m=candidates[j];
          if (j && m<=0) continue;
          if (!m && starting) continue;
          const float amp=float(dependent ? latticeMagnitude(st,m,qs[i]) : I(m)*qs[i]);
          const float bits=(starting ? 0.f : price(ctx,m!=0)) +
              (m ? signBits+levelBits(ctx,min(5,band),m) : 0.f);
          const float score=curr.score + (amp-2.f*magnitude)*amp + lambda*bits;
          const int to=dependent ? nextQuantState(st,m) : 0;
          if (score < next[to].score) {
            next[to]=curr;
            next[to].score=score;
            next[to].level=m;
            next[to].predecessor=from;
            next[to].clipped[i/32] |= uint64_t(min(3,m)) << (2*(i%32));
          }
        }
      };
      for (int st=0; st<states; ++st)
        if (previous[st].score<HUGE_VALF) expand(previous[st],st,st,false);
      const Path start{lambda*startBits(k)};
      expand(start,0,-1,true);
      for (int st=0; st<states; ++st) back[k][st]={next[st].level,next[st].predecessor};
      previous=next;
    }
    int best=-1;
    float score=0.f;
    for (int st=0; st<states; ++st)
      if (previous[st].score < score) { score=previous[st].score; best=st; }
    if (best<0) return false;  // the zero block is already tested by pixelQuant
    fill_n(proposal,n,0);
    for (int k=0; best>=0 && k<=first; ++k) {
      const auto choice=back[k][best];
      const int i=scan[k];
      proposal[i]=target[i]<0 ? -choice.level : choice.level;
      best=choice.predecessor;
    }
    return true;
  }
