// ILS1/2 use a single range stream per strip. ILS3 stores an explicit
// row directory and G/R/B streams per strip. A consumer only reads pixels
// in the rows published by its predecessor. Even modes code R and B directly.
// Modes 3/4 select a strong direction, 5/6 blend it, 7/8 weight six predictors.
namespace spatial {
struct Bias {
  int score = 0, n = 0;
  void learn(int error) {
    score = clamp(score + (error >> logFloor(8 + n)), -524288, 524288);
    n += n < 254;
  }
};

// Sample the same causal median predictor in both representations. The choice
// is signalled, so neither the sample lattice nor the proxy is part of decoding.
int choose(const V& raw, int w, int h) {
  int64_t direct = 0, diff = 0;
  for (int y = 1; y < h; y += 4) {
    for (int x = 1; x < w; x += 4) {
      const auto* p = raw.data() + 6 * (y * w + x);
      for (int c : {0, 4}) {
        auto cost = [&](bool subtract) {
          auto at = [&](int i) { return int(p[6*i+c]) - (subtract ? p[6*i+2] : 0); };
          int l = at(-1), n = at(-w);
          int e = at(0) - clamp(l + n - at(-w-1), min(l,n), max(l,n));
          return logFloor(1 + abs(e));
        };
        direct += cost(false);
        diff += cost(true);
      }
    }
  }
  return 10 * direct <= 11 * diff ? 2 : 1;
}

#ifdef IPL_RUNTIME
#include "decode_bias.inc"
#endif
struct Planes {
  vector<int8_t> green, red;
  mutex lock;
  condition_variable progress;
  int ready[2]{};
  bool failed=false;
};

template<bool enc, bool rich, int width = -1>
#ifdef IPL_RUNTIME
__declspec(noinline)
#endif
void strip(V& bytes, uint8_t* rgb, int w, int h, bool direct, int mode, int plane, Planes& shared) {
  auto lg = [](unsigned v) {
#ifdef IPL_RUNTIME
    if constexpr (width >= cpu::avx2) return int(31 - __lzcnt(v));
#endif
    return logFloor(v);
  };
  jpeg::Range<enc> rc(bytes, false);
  vector<int> top(w), errors(w);
  auto& green = shared.green;
  auto& red = shared.red;
  for (int channel=0;channel<3;++channel) {
    if (plane>=0 && channel!=plane) continue;
    const int c = channel==0 ? 1 : channel==1 ? 0 : 2;
    constexpr int stride = rich ? 7936 : 1664;
    vector<conditional_t<(width >= 0), int, Bias>> table(26 * stride);
    // Start the learning schedule at log2(16) for the new modes.
    if (mode>=3) {
      if constexpr (width>=0) fill(table.begin(),table.end(),8);
      else for (auto& state:table) state.n=8;
    }
    vector<int> older(rich ? w : 0), zeros(rich ? w : 0);
    vector<array<int,6>> history(mode>=7 ? w+2 : 0);
    int run = 0;
    fill(top.begin(), top.end(), 0);
    fill(errors.begin(), errors.end(), 0);
    for (int y = 0; y < h; ++y) {
      if (plane>0 && !(y%16)) {
        unique_lock<mutex> guard(shared.lock);
        shared.progress.wait(guard,[&]{ return shared.failed || shared.ready[plane-1]>=min(h,y+16); });
        ck(!shared.failed);
      }
      int left = top[0], nw = left, last = 0, ll = left;
      for (int x = 0; x < w; ++x) {
        int k = y * w + x;
        auto* pixel = rgb + 6 * k;
        int base = c == 1 || direct ? 0 : pixel[2];
        int n = y ? top[x] : left, ne = y && x + 1 < w ? top[x + 1] : n;
        int pred = clamp(clamp(left + n - nw, min(left, n), max(left, n)), -base, 255 - base);
        int dx = n - nw, dy = left - nw;
        int ax = abs(dx) + abs(left - ll) + abs(ne - n);
        int ay = abs(dy) + (rich ? abs(n - older[x]) : 0);
        const int candidates[]={pred,left,n,left+n-nw,(left+n+1)>>1,pred+((last+errors[x])>>2)};
        if (mode>=7 && x && y) {
          int sum=0, norm=0;
          for (int j=0;j<6;++j) {
            int weight=4096/(4+history[x][j]+history[x+1][j]+history[x+2][j]);
            sum+=candidates[j]*weight;
            norm+=weight;
          }
          pred=clamp((sum+(norm>>1)-(sum<0?norm-1:0))/max(norm,1),-base,255-base);
        } else if (mode>=3 && x && y) {
          if (mode<=4) {
            if (ax>3*ay+2) pred=clamp(n,-base,255-base);
            else if (ay>3*ax+2) pred=clamp(left,-base,255-base);
          } else if (abs(ax-ay)>8) {
            pred=clamp((pred+(ax>ay?n:left)+1)>>1,-base,255-base);
          }
        }
        int energy = abs(last) + abs(errors[x]) + abs(ne - n);
        int act = lg(1 + energy);
        int shape = (1 + (dx > 0) - (dx < 0)) * 3 + 1 + (dy > 0) - (dy < 0);
        int light = green[k];
        int other = red[k];
        int bias = last + errors[x];
        int sign = bias < 0 ? -1 : 1;
        int delta = enc ? int8_t(sign * (int(pixel[2*c]) - base - pred)) : 0;
        int u = abs(delta);
        // The sign decision follows the magnitude. Every other feature uses
        // only earlier samples in the strip or already reconstructed planes.
        alignas(64) int ctx[16];
        int mag = 0;
        if constexpr (rich) {
          auto level = [&](int v) { return min(7, lg(1 + abs(v))); };
          auto bucket = [&](int v) { return 2 * level(v) + (v * sign < 0); };
          int dir = (ax > 2*ay) + 2*(ay > 2*ax);
          bool flat = abs(dx) + abs(dy) + abs(ne - n) <= 2;
          ctx[0] = 1664 + min(9, lg(1+run))*32 + level(zeros[x])*4 + 2*flat + (pred == left);
          ctx[1] = 2048 + dir*128 + level(ax)*16 + level(ay)*2 + (dx*dy < 0);
          ctx[2] = 2560 + act*64 + level(light)*8 + level(other);
          ctx[3] = 3200 + level(pred-left)*64 + level(pred-n)*8 + level(pred-ne);
          ctx[4] = 4096 + bucket(pred-left)*16 + bucket(pred-n);
          ctx[5] = 5120 + (mode>=7 ? pred+base : bucket(dx)*16+bucket(dy));
          ctx[6] = 5376 + bucket(light)*16 + bucket(other);
          int gl = c == 1 || !x ? 0 : pixel[2] - pixel[-4];
          int gn = c == 1 || !y ? 0 : pixel[2] - pixel[2-6*w];
          ctx[7] = 6400 + (mode>=3 ? min(7,act)*32+((pred+base)>>3) : bucket(gl)*16+bucket(gn));
          if (c == 1) ctx[8] = 6656 + bucket(last)*16 + bucket(errors[x]);
          else {
            int a = left - pixel[2] + gl, b = n - pixel[2] + gn;
            int corner = nw - (x && y ? pixel[2-6*w-6] : pixel[2]-gl);
            int alt = clamp(pixel[2] + clamp(a+b-corner,min(a,b),max(a,b)),0,255);
            ctx[8] = 6656 + bucket(alt-pred)*16;
          }
          ctx[9] = 6912 + bucket(pred-left-n+nw)*64 + min(7,act)*8;
        }
#ifdef IPL_RUNTIME
        if constexpr (width >= 0) {
          ctx[10] = act * 10 + lg(1 + abs(dx) + abs(dy));
          ctx[11] = 128 + shape * 10 + act;
          ctx[12] = 256 + lg(1 + abs(light)) * 20 + act * 2 + (light * sign < 0);
          ctx[13] = 512 + lg(1 + abs(last)) * 40 + lg(1 + abs(errors[x])) * 4 +
                    2 * (last * errors[x] < 0) + (left == n);
          ctx[14] = 1024 + min(7, lg(1 + abs(other))) * 32 + act * 2 + (other * sign < 0);
          ctx[15] = 1280 + (pred + base == 0 || pred + base == 255 ? 1 : pred == 0 ? 2 : 0) * 128 +
                    shape * 10 + min(9, abs(last) + abs(errors[x]));
        }
#endif
        auto bit = [&](int node, int value) {
          auto* t = table.data() + node * stride;
#ifdef IPL_RUNTIME
          if constexpr (width >= 0) return spatialBit<width>(rc,t,ctx,value);
          else
#endif
          {
            auto& a = t[act * 10 + lg(1 + abs(dx) + abs(dy))];
            auto& b = t[128 + shape * 10 + act];
            auto& d = t[256 + lg(1 + abs(light)) * 20 + act * 2 + (light * sign < 0)];
            auto& e = t[512 + lg(1 + abs(last)) * 40 + lg(1 + abs(errors[x])) * 4 +
                        2 * (last * errors[x] < 0) + (left == n)];
            auto& f = t[1024 + min(7, lg(1 + abs(other))) * 32 + act * 2 + (other * sign < 0)];
            auto& g = t[1280 + (pred + base == 0 || pred + base == 255 ? 1 : pred == 0 ? 2 : 0) * 128 +
                        shape * 10 + min(9, abs(last) + abs(errors[x]))];
            int sum = a.score + b.score + d.score + e.score + f.score + g.score;
            if constexpr (rich) for (int i=0;i<10;++i) sum += t[ctx[i]].score;
            int p = jpeg::odds.p[512 + clamp((sum + 512) >> 10, -512, 512)];
            rc.prob[0] = uint16_t(p);
            int v = rc.bit(0, value);
            int err = (v << 16) - p;
            a.learn(err); b.learn(err); d.learn(err); e.learn(err); f.learn(err); g.learn(err);
            if constexpr (rich) for (int i=0;i<10;++i) t[ctx[i]].learn(err);
            return v;
          }
        };
        int len = 0;
        while (len < 8 && bit(len, u >= (2 << len) - 1)) ++len;
        int code = 1;
        for (int j = len - 1; j >= 0; --j)
          code = code * 2 + bit(j == len - 1 ? 8 + len : 17 + j, (u + 1) & (1 << j));
        u = code - 1;
        ck(u <= 128);
        if constexpr (rich) {
          mag = width >= 0 ? len : lg(1 + u);
          ctx[4] += 256 * min(3, mag);
          ctx[6] += 256 * min(3, mag);
          ctx[9] += mag;
          older[x] = n;
          ll = left;
          run = u ? 0 : run + 1;
          zeros[x] = u ? 0 : zeros[x] + 1;
        }
        last = sign * (u && bit(25, delta < 0) ? -u : u);
        if (!enc) pixel[2*c] = uint8_t(base + pred + last);
        if (c == 1) green[k] = int8_t(last);
        if (c == 0) red[k] = int8_t(last);
        if (mode>=7) {
          for (int j=0;j<6;++j) {
            int distance=abs(int(pixel[2*c])-base-candidates[j]);
            history[x+1][j]=(history[x+1][j]+history[x][j]+2*distance+1)>>2;
          }
        }
        errors[x] = last;
        nw = n;
        top[x] = left = int(pixel[2*c]) - base;
      }
      if (plane>=0 && plane<2 && ((y+1)%16==0 || y+1==h)) {
        { lock_guard<mutex> guard(shared.lock); shared.ready[plane]=y+1; }
        shared.progress.notify_all();
      }
    }
  }
  rc.finish();
}

template<bool enc>
V process(V& raw, const V& packet, int w, int h, int workers, int mode = 0) {
  checkBlockFrame(w, h, 8);
  if (!enc) raw.resize(size_t(w) * h * 6);
  if (!enc && packet[3]!='1') {
    mode=packet.at(13);
    ck(packet[3]=='2' ? mode==1 || mode==2 : mode>=3 && mode<=8);
  }
  const bool split=mode>=3;
  const int planes=split ? 3 : 1;
  size_t pos=mode ? 14 : 13;
  int count=min(h,1+(w*h-1)/600000);
  vector<int> boundaries{0};
  if (split) {
    if constexpr (enc) {
      count=1+(w*h-1)/(mode<=4 ? 850000 : 1500000);
      if (count>5) count=((count+4)/5)*5;
      count=min({count,h,64});
      // Equalize estimated entropy work, keeping every row in raster order.
      vector<int64_t> cost(h+1);
      for (int y=0;y<h;++y) {
        int work=1;
        for (int x=1;x<w;x+=8) {
          const auto* g=raw.data()+6*(y*w+x)+2;
          work+=3+logFloor(1+abs(g[0]-g[-6])+(y?abs(g[0]-g[-6*w]):0));
        }
        cost[y+1]=cost[y]+work;
      }
      for (int i=1;i<count;++i) {
        int cut=int(lower_bound(cost.begin(),cost.end(),cost.back()*i/count)-cost.begin());
        boundaries.push_back(clamp(cut,boundaries.back()+1,h-count+i));
      }
      boundaries.push_back(h);
    } else {
      count=int(getLE(packet,pos,2)); pos+=2;
      ck(count>0 && count<=min(h,64));
      for (int i=0;i<count;++i) {
        int end=int(getLE(packet,pos,2)); pos+=2;
        ck(end>boundaries.back() && end<=h);
        boundaries.push_back(end);
      }
      ck(boundaries.back()==h);
    }
  } else {
    for (int i=1;i<=count;++i) boundaries.push_back(i*h/count);
  }
  vector<Planes> states(count);
  vector<Job> jobs(count*planes);
  for (int i=0;i<count;++i) {
    int y=boundaries[i], rows=boundaries[i+1]-y;
    states[i].green.resize(w*rows);
    states[i].red.resize(w*rows);
    for (int c=0;c<planes;++c) {
      auto& job=jobs[i*planes+c];
      job.rect={0,y,w,rows};
      if (!enc) {
        ck(pos+4<=packet.size());
        size_t len=getLE(packet,pos,4); pos+=4;
        ck(len>=4 && len<=packet.size()-pos);
        job.bitstream.assign(packet.begin()+pos,packet.begin()+pos+len);
        pos+=len;
      }
    }
  }
  if (!enc) ck(pos==packet.size());
  // Queue producers before consumers. A failed producer releases both waiters.
  runJobs(jobs,workers,[&](Job& job) {
    int id=int(&job-jobs.data());
    auto& state=states[id/planes];
    auto* p=raw.data()+size_t(job.rect.y)*w*6;
    try {
      auto kernel=strip<enc,false>;
      if (mode) {
#ifdef IPL_RUNTIME
        kernel=strip<enc,true,cpu::scalar>;
        if (cpu::caps().width==cpu::avx512) kernel=strip<enc,true,cpu::avx512>;
        if (cpu::caps().width==cpu::avx2) kernel=strip<enc,true,cpu::avx2>;
#else
        kernel=strip<enc,true>;
#endif
      }
      kernel(job.bitstream,p,w,job.rect.h,mode && !(mode&1),mode,split?id%3:-1,state);
    } catch (...) {
      { lock_guard<mutex> guard(state.lock); state.failed=true; }
      state.progress.notify_all();
      throw;
    }
  },0,int(jobs.size()));
  if (!enc) {
    ck(checksum(raw)==getLE(packet,9,4));
    return move(raw);
  }
  V out{'I','L','S',uint8_t(split?'3':mode?'2':'1')};
  putLE(out,w,2);
  putLE(out,h,2);
  out.push_back(8);
  putLE(out,checksum(raw),4);
  if (mode) out.push_back(uint8_t(mode));
  if (split) {
    putLE(out,count,2);
    for (int i=1;i<=count;++i) putLE(out,boundaries[i],2);
  }
  for (auto& job:jobs) {
    putLE(out,uint32_t(job.bitstream.size()),4);
    append(out,job.bitstream);
  }
  return out;
}
}
