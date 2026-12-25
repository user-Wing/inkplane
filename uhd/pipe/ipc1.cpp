// generated from frozen IPC1 by native10/build.py
// IPC1-chroma v1 -- standalone intra-only SINGLE-PLANE chroma codec.
//
// Not AV1 / AV2 / AVIF.  No external codec, no sidecar data: the decoder needs
// only this binary and the .ipc1 file.  Normative text: docs/SPEC.zh.md.
//
// The untagged v1 header is 23 bytes. Tagged v2 adds 4 bytes describing the
// native component samples, not a second plane or a color conversion program.
// See SPEC for field offsets, integrity rules, and tool flags (including 512).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "tables.inc"

#include <immintrin.h>
#include "residual_simd.hpp"
#include "speed_kernels.hpp"

// For the four DCT matrices, width * max(abs(weight)) <= 1024.
// The largest 10-bit two-pass dot sum is therefore at most 1023 * 1024^2.
static inline int dotDct10(const int* matrix, const int* data, int n) {
  __m128i a;
  if (n == 4) {
    a = _mm_mullo_epi32(_mm_loadu_si128((const __m128i*)matrix), _mm_loadu_si128((const __m128i*)data));
  } else {
    __m256i z = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 8) {
      const auto m = _mm256_loadu_si256((const __m256i*)(matrix + i));
      const auto d = _mm256_loadu_si256((const __m256i*)(data + i));
      z = _mm256_add_epi32(z, _mm256_mullo_epi32(m, d));
    }
    a = _mm_add_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256(z, 1));
  }
  a = _mm_hadd_epi32(a, a);
  a = _mm_hadd_epi32(a, a);
  return _mm_cvtsi128_si32(a);
}


using namespace std;
using V = vector<uint8_t>;
using I = int64_t;

static void ckImpl(bool ok, int line) {
  if (!ok) {
    fprintf(stderr, "ipc1 check failed at line %d\n", line);
    throw runtime_error("ipc1: invalid argument or inconsistent stream");
  }
}
#define ck(x) ckImpl((x), __LINE__)
static V loadFile(const char* p) {
  ifstream f(p, ios::binary);
  ck(f.good());
  return V(istreambuf_iterator<char>(f), {});
}
static void saveFile(const char* p, const V& v) {
  ofstream f(p, ios::binary);
  f.write((const char*)v.data(), (streamsize)v.size());
  ck(f.good());
}
static void putLE(V& v, uint32_t a, int n) { while (n--) { v.push_back(uint8_t(a & 255)); a >>= 8; } }
static uint32_t getLE(const V& v, size_t o, int n) {
  uint32_t a = 0;
  for (int k = n - 1; k >= 0; k--) a = (a << 8) | v.at(o + k);
  return a;
}
static uint32_t crc32part(uint32_t c, const V& v, size_t start, size_t end) {
  return ~uint32_t(::crc32(uLong(~c),v.data()+start,uInt(end-start)));
}
static uint32_t crc32(const V& v, size_t start = 0) { return ~crc32part(~0u, v, start, v.size()); }
static inline int rnd(I a, I n) { return a >= 0 ? int((a + n / 2) / n) : -int((-a + n / 2) / n); }
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

// --------------------------------------------------------- arithmetic coder ---
enum SyntaxBucket { B_OTHER, B_GEOM, B_CBP, B_SIG, B_MODE, B_TX, B_SPLIT,
                    B_EOB, B_LEVEL, B_LOW, B_SIGN, NBUCKET };
#include "trace.inc"
#include "color_mix.inc"
struct AC {
  ColorMix* mixAdjust=nullptr;
  AC* calibratedOut=nullptr;
  NtTrace* ntTrace = nullptr;
  bool enc;
  int xSyntax=0;
  bool measureCost;
  uint32_t lo = 0, hi = ~0u, val = 0;
  int pending = 0;
  size_t pos = 0;
  V b;
  vector<uint16_t> p,slow;
  int cdfMode=0,stepSyntax=0;
  vector<uint8_t> cdfAge;
  vector<uint32_t> cdfSlow;
  vector<int16_t> cdfLocal;
  array<int16_t,NBUCKET> cdfMix{};
  void enableCountCDF(int mode) {
    ck(mode>=1 && mode<=3 && !cdfMode);
    cdfMode=mode;
    cdfAge.resize(p.size());
    if (mode>=2) cdfSlow.assign(p.size(),2048u*16);
    if (mode==3) cdfLocal.resize(p.size());
  }
  int wideEstimate(int c) const {
    const int bias=cdfMode==3 ? cdfLocal[c] : cdfMix[bucket];
    const int w=clampi(12+rnd(bias,64),1,15);
    return (p[c]*(16-w)+int(cdfSlow[c]>>4)*w+8)>>4;
  }
  int countStep(int c,int x,int sh) const {
    const int z=p[c],d=x?z:4096-z;
    return clampi(z+(x?-1:1)*max(1,d>>sh),1,4095);
  }
  void advanceCDF(int c,int x) {
    const int age=cdfAge[c];
    cdfAge[c]=uint8_t(min(63,age+1));
    const int fixed=(bucket==B_SIGN || bucket==B_LOW), meta=(bucket==B_MODE || bucket==B_SPLIT || bucket==B_TX);
    if (cdfMode==1) {
      p[c]=uint16_t(countStep(c,x, age<8?4:age<24?5:fixed?7:meta?6:5));
      return;
    }
    const int l=cdfSlow[c]>>4,f=p[c],est=wideEstimate(c);
    const int better=x?f-l:l-f;
    int16_t& bias=cdfMode==3 ? cdfLocal[c] : cdfMix[bucket];
    const int gain=clampi(rnd(40*better,128+(x?4096-est:est)),-80,80);
    bias=int16_t(clampi(bias+gain-rnd(bias,160),-704,192));
    const int z=cdfSlow[c],d=(x?0:65536)-z;
    cdfSlow[c]=uint32_t(clampi(z+rnd(d,1<<(age<8?5:age<24?6:fixed?9:8)),16,65520));
    p[c]=uint16_t(countStep(c,x, fixed?5:4));
  }
  void enableTwin() {slow.assign(p.size(),2048);}
  int shared(int c) const {
    if (cdfMode>=2) return wideEstimate(c);
    if (slow.empty()) return p[c];
    const int w=(bucket==B_SIGN || bucket==B_LOW)?6:bucket==B_SIG?3:4;
    return (p[c]*(8-w)+slow[c]*w+4)>>3;
  }
  // A syntax-only recoder can mirror decoded binary values into another
  // arithmetic stream. Ordinary codec operation has no mirror.
  AC* mirror = nullptr;
  // Ideal binary symbol lengths in bits; excludes arithmetic termination/padding.
  array<double, NBUCKET> cost{};
  int bucket = B_OTHER;
  AC(bool e, V v, int nctx) : enc(e), measureCost(e && getenv("IPC1_COST")), b(move(v)) {
    p.assign(nctx, 2048);
    if (!enc) for (int i = 0; i < 32; i++) val = (val << 1) | raw();
  }
  int raw() { ck(pos < b.size() * 8); int x = (b[pos / 8] >> (7 - (pos % 8))) & 1; ++pos; return x; }
  void put(int v) {
    if (pos % 8 == 0) b.push_back(0);
    int m = 1 << (7 - (pos % 8));
    b[pos / 8] = uint8_t((b[pos / 8] & ~m) | (v ? m : 0));
    ++pos;
  }
  void emit(int v) { put(v); while (pending) { put(1 - v); --pending; } }
  // The auxiliary mix stream receives a fully specified probability.
  // It needs no second context estimator or recursive bitCore dispatch.
  void calibratedBit(int x,unsigned pr) {
    const uint32_t mid=lo+uint32_t(((uint64_t(hi)-lo+1)*pr)>>12)-1;
    if (x) lo=mid+1; else hi=mid;
    while (((lo^hi)&0x80000000u)==0) {
      emit(lo>>31);
      lo<<=1; hi=(hi<<1)|1;
    }
    while (lo & ~hi & 0x40000000u) {
      ++pending;
      lo=(lo<<1)^0x80000000u;
      hi=((hi<<1)|1)^0x80000000u;
    }
  }
  // Position advances monotonically during a trial. A winner only needs
  // the updates after the first byte shared with its competing branch.
  struct Change {uint32_t byte;uint16_t ctx,before,after;};
  // Private tape, never serialized. Keep the exact virtual coder interval
  // for rate decisions. Replay the committed bins into the full syntax model.
  bool tapeMode=false;
  vector<int>* voteInput=nullptr;
  // Low word is [16-bit context, 15-bit old probability, symbol].
  // High word is the original byte offset, so changes in the common
  // partial byte are undone before restoring a winning suffix.
  bool fused=false;
  vector<uint64_t> tape;
  size_t cursor=0;
  inline int tapeBit(int c,int x,int chance){
    if(!enc){ck(cursor<tape.size());return tape[cursor++]&1;}
    uint64_t symbol=(uint64_t(pos/8)<<32)|(x!=0);
    if(fused)symbol|=uint64_t(c)<<16|unsigned(p[c])<<1;
    tape.push_back(symbol);
    unsigned pr=chance?chance:p[c];
    uint32_t m=lo+uint32_t(((uint64_t(hi)-lo+1)*pr)>>12)-1;
    if(x)lo=m+1;else hi=m;
    int k=_lzcnt_u32(lo^hi);
    if(k){pos+=k+pending;pending=0;lo<<=k;hi=~((~hi)<<k);}
    while(lo&~hi&0x40000000u){
      ++pending;lo=(lo<<1)^0x80000000u;hi=((hi<<1)|1)^0x80000000u;
    }
    p[c]=uint16_t(countStep(c,x,5));
    return x;
  }
  bool sparseUndo=false;
  vector<Change> undo;
  inline int bitCore(int c, int x, int chance=0) {
    if(tapeMode)return tapeBit(c,x,chance);
    // Ordinary mode trials only adapt the short-memory probability.
    if (enc && !continuation && !mixAdjust && !cdfMode && slow.empty() && !measureCost) {
      const auto next=uint16_t(countStep(c,x,5));
      if(sparseUndo && next!=p[c])undo.push_back({uint32_t(pos/8),uint16_t(c),p[c],next});
      calibratedBit(x,chance ? chance : p[c]);
      p[c]=next;
      return x;
    }
    const size_t ntBefore = pos;
    uint32_t pr = swift.reading ? chance : !swift.zero.empty() ? swift.general(c) :
                  chance ? unsigned(chance) : unsigned(shared(c));
    PriceTrial trial{};
    if (continuation) pr=priceBefore(trial,c,pr,chance!=0);
    Correction correction;
    if (gradient && continuation) pr=correctBefore(correction,pr);
    array<unsigned,8> keys;
    int adjusted=0;
    if (mixAdjust) {
      adjusted=mixAdjust->predict(c,bucket,pr,keys);
      if (!calibratedOut) pr=adjusted;
    }
    uint32_t mid = lo + uint32_t(((uint64_t(hi) - lo + 1) * pr) >> 12) - 1;
    if (!enc) x = val > mid;
    if (mixAdjust) {
      mixAdjust->update(c,bucket,adjusted,x,keys);
      if (calibratedOut) calibratedOut->calibratedBit(x,adjusted);
    }
    if (gradient && continuation) correctAfter(correction,x);
    if (continuation) priceAfter(trial,c,x);
    if (measureCost) {
      // p[c] is the probability of a 0 bit: it sizes the [lo,mid] interval.
      unsigned px = x ? 4096 - pr : pr;
      cost[bucket] += 12.0 - std::log2(double(px));
    }
    if (x) lo = mid + 1; else hi = mid;
    if (!swift.zero.empty()){if(!swift.reading)swift.update(c,x);}
    else if (cdfMode) advanceCDF(c,x);
    else p[c]=uint16_t(countStep(c,x,5));
    if (!slow.empty()) {
      const int a=slow[c],d=(x?0:4096)-a;
      slow[c]=uint16_t(clampi(a+rnd(d,128),1,4095));
    }
    while (((lo ^ hi) & 0x80000000u) == 0) {
      if (enc) emit(lo >> 31);
      lo <<= 1; hi = (hi << 1) | 1;
      if (!enc) val = (val << 1) | raw();
    }
    while (lo & ~hi & 0x40000000u) {
      if (enc) ++pending;
      lo = (lo << 1) ^ 0x80000000u;
      hi = ((hi << 1) | 1) ^ 0x80000000u;
      if (!enc) val = ((val << 1) | raw()) ^ 0x80000000u;
    }
    if (!enc && ntTrace) ntTrace->debit(bucket, pos - ntBefore);
    return x;
  }
  inline int bit(int c, int x = 0, int mirrorCtx = -1) {
    x = bitCore(c, x);
    if (mirror) {
      mirror->bucket = bucket;
      mirror->bitCore(mirrorCtx < 0 ? c : mirrorCtx, x);
    }
    return x;
  }
  #include "rich_ac.inc"
  #include "prefix_entropy.inc"
  int fixed(int c, int n, int v = 0) {
    int k = 0;
    for (int i = n - 1; i >= 0; i--) k = k * 2 + bit(c + n - 1 - i, (v >> i) & 1);
    return k;
  }
  void flushEnc() {
    if(tapeMode){
      pos=((pos+pending+2+7)/8+4)*8;
      pending=0;b.resize(pos/8);
      return;
    }
    ++pending;
    emit(lo >= 0x40000000u);
    while (pos % 8) put(0);
    for (int i = 0; i < 32; i++) put(0);
  }

  // Entropy rate of a real coder state, before final byte padding/trailer. The
  // interval width resolves ties between branches with the same renorm count.
  double rdBits() const {
    return double(pos) + pending + 32.0 - std::log2(double(uint64_t(hi) - lo + 1));
  }

  struct Checkpoint {
    size_t pos, bytes;
    int pending, bucket;
    uint32_t lo, hi, val;
    uint8_t tail;
    vector<uint16_t> prob;
    vector<Change> redo;
    size_t mark=0;
    vector<uint64_t> selected;
    size_t inputMark=0;
    vector<int> voteSuffix;
    array<double, NBUCKET> cost;
    V suffix;
    // Most trials only rewind. Save the appended suffix when a tree branch
    // may need to be restored after a competing branch has overwritten it.
    void save(const AC& a, size_t suffixFrom = SIZE_MAX) {
      pos = a.pos; bytes = a.b.size(); pending = a.pending; bucket = a.bucket;
      lo = a.lo; hi = a.hi; val = a.val;
      if(a.tapeMode){
        mark=a.tape.size();
        if(suffixFrom!=SIZE_MAX)while(mark && (a.tape[mark-1]>>32)>=suffixFrom)--mark;
        selected.assign(a.tape.begin()+mark,a.tape.end());
        if(a.voteInput) {
          auto& v=*a.voteInput;
          inputMark=v.size();
          while(inputMark && size_t(v[inputMark-1])>mark)inputMark-=v[inputMark-2];
          voteSuffix.assign(v.begin()+inputMark,v.end());
        }
        if(!a.fused)prob=a.p;
        return;
      }
      tail = pos % 8 ? a.b.back() : 0;
      if(a.sparseUndo){
        mark=a.undo.size();
        if(suffixFrom!=SIZE_MAX)
          while(mark && a.undo[mark-1].byte>=suffixFrom)--mark;
        redo.assign(a.undo.begin()+mark,a.undo.end());
      }else prob=a.p;
      if (a.measureCost) cost = a.cost;
      suffix.assign(a.b.begin() + min(bytes, suffixFrom), a.b.end());
    }
    void restore(AC& a) const {
      a.pos = pos; a.pending = pending; a.bucket = bucket;
      a.lo = lo; a.hi = hi; a.val = val;
      if(a.tapeMode){
        ck(a.tape.size()>=mark);
        if(a.fused){
          while(a.tape.size()>mark){
            uint32_t bin=uint32_t(a.tape.back());a.tape.pop_back();
            a.p[bin>>16]=uint16_t((bin>>1)&32767);
          }
          for(uint64_t entry:selected){
            uint32_t bin=uint32_t(entry),c=bin>>16;
            a.p[c]=uint16_t(a.countStep(c,bin&1,5));
          }
        }else{
          a.tape.resize(mark);a.p=prob;
        }
        a.tape.insert(a.tape.end(),selected.begin(),selected.end());
        if(a.voteInput) {
          auto& v=*a.voteInput;
          ck(inputMark<=v.size());
          v.resize(inputMark);
          v.insert(v.end(),voteSuffix.begin(),voteSuffix.end());
        }
        return;
      }
      if(a.sparseUndo){
        ck(a.undo.size()>=mark);
        while(a.undo.size()>mark){
          auto z=a.undo.back();a.p[z.ctx]=z.before;a.undo.pop_back();
        }
        for(auto z:redo)a.p[z.ctx]=z.after;
        a.undo.insert(a.undo.end(),redo.begin(),redo.end());
      }else a.p=prob;
      if (a.measureCost) a.cost = cost;
      a.b.resize(bytes);
      std::copy(suffix.begin(), suffix.end(), a.b.end() - suffix.size());
      if (pos % 8) a.b.back() = tail;
    }
  };
};

// -------------------------------------------------------------- contexts -----
// Non-overlapping context ranges.  Keep the layout explicit so adding a syntax
// element cannot silently collide with another model (which would still decode,
// but the two elements would corrupt each other's probabilities).
static const int NSIZE = 4;   // 4,8,16,32
static const int NGRP = 3;    // neighbour occupancy class
static const int CX_MODE = 0;        //   0..11  12
static const int CX_MODEID = 12;     //  12..71  60   (5 contexts per slot)
static const int CX_SPLIT = 72;      //  72..75   4
static const int CX_GEOM = 76;       //  76..83   8
static const int CX_CBP = 84;        //  84..95  12
static const int CX_SIG = 96;        //  96..167 72
static const int CX_LEVEL = 168;     // 168..263 96  (6 bands x 16 prefix ctx)
static const int CX_LOW = 264;       // 264..407 144 (6 bands x 24 low-bit ctx)
static const int CX_SIGN = 408;      // 408..409  2  (DC, AC)
static const int CX_EOB = 410;       // 410..457 48  (up to 12 contexts/class)
static const int CX_TX = 458;        // 458..469 12
static const int NCTX = 480;
static constexpr int F_REVERSE_COEFF = 512;
static constexpr int CX_REV_EOB_PREFIX = NCTX;                 // 480..519: size × 10
static constexpr int CX_REV_EOB_LOW = CX_REV_EOB_PREFIX + 40;  // 520..559: size × 10
static constexpr int CX_REV_BASE = CX_REV_EOB_LOW + 40;        // 560..799
static constexpr int NCTX_REV = CX_REV_BASE + 2 * 8 * 5 * 3;   // size class, band, energy, decision
static constexpr int F_LOCAL_LINE = 1024;
static constexpr int F_NEAR_COEFF = 2048;  // same symbols, adjacent chroma context taps
static constexpr int CX_LOCAL_TILE = NCTX_REV;                // 800
static constexpr int CX_LOCAL_ON = CX_LOCAL_TILE + 1;         // 801..804
static constexpr int CX_LOCAL_A = CX_LOCAL_ON + 4;            // 805..808
static constexpr int CX_LOCAL_B = CX_LOCAL_A + 4;             // 809..812
static constexpr int CX_LOCAL_L = CX_LOCAL_B + 4;             // 813..828
static constexpr int CX_LOCAL_R = CX_LOCAL_L + 16;            // 829..844
static constexpr int CX_LOCAL_USE = CX_LOCAL_R + 16;          // 845..853
static constexpr int NCTX_LOCAL = CX_LOCAL_USE + 3 * NGRP;
static constexpr int F_RECT = 4096;
static constexpr int CX_RECT_BINARY = NCTX_LOCAL;             // 854..856: parent 8/16/32
static constexpr int CX_RECT_AXIS = CX_RECT_BINARY + 3;       // 857..859: parent 8/16/32
static constexpr int NCTX_RECT = CX_RECT_AXIS + 3;
static constexpr int F_TEMPLATE = 8192;
static constexpr int F_TEMPLATE_SELECT = 16384;
static constexpr int CX_TEMPLATE = NCTX_RECT;                // 860..867: square/rect × size
static constexpr int NCTX_TEMPLATE = CX_TEMPLATE + 2 * NSIZE;
static constexpr int F_ADAPT = 32768;
static constexpr int CX_ADAPT_ON = NCTX_TEMPLATE;             // 868..871: square/rect × max side 8/16
static constexpr int CX_ADAPT_PARAM = CX_ADAPT_ON + 4;         // 872..876: axis, predictor, step
static constexpr int CX_ADAPT_RES = CX_ADAPT_PARAM + 5;        // 877..1068: activity × recent nz × 16
static constexpr int CX_ADAPT_ESCAPE = CX_ADAPT_RES + 12 * 16; // 1069..1084: bounded escape suffix
static constexpr int NCTX_ADAPT = CX_ADAPT_ESCAPE + 16;
static constexpr int T_RAIL = 1, T_SHEAR = 2, T_CROSS = 4, T_RAIL_MODEL = 8, T_EXTEND = 16, T_STEP = 32,
                     T_STEP_MODEL = 64; // v3 tool byte
static constexpr int CX_RAIL_ON = NCTX_ADAPT;               // 1085..1090: shape x max side 8/16/32
static constexpr int CX_RAIL_AXIS = CX_RAIL_ON + 6;          // 1091
static constexpr int CX_RAIL_SLOPE = CX_RAIL_AXIS + 1;        // 1092..1095: bounded unary magnitude
static constexpr int CX_RAIL_SIGN = CX_RAIL_SLOPE + 4;        // 1096
static constexpr int CX_RAIL_SHEAR = CX_RAIL_SIGN + 1;        // 1097..1099: max side 8/16/32
static constexpr int NCTX_RAIL = CX_RAIL_SHEAR + 3;
static constexpr int CX_RAIL_NEIGHBOR = NCTX_RAIL;            // 1100..1117: shape/size x available count
static constexpr int CX_RAIL_REPEAT = CX_RAIL_NEIGHBOR + 18; // 1118..1120: one/different/same
static constexpr int NCTX_RAIL_MODEL = CX_RAIL_REPEAT + 3;
static constexpr int CX_STEP_ON = NCTX_RAIL_MODEL;             // 1121..1124: shape and size
static constexpr int CX_STEP_BAND = CX_STEP_ON + 4;            // 1125..1128
static constexpr int CX_STEP_AXIS = CX_STEP_BAND + 4;          // 1129..1130: step or band
static constexpr int CX_STEP_PARAM = CX_STEP_AXIS + 2;         // 1131..1250: five groups of 24
static constexpr int NCTX_STEP = CX_STEP_PARAM + 24 * 5;
static constexpr int CX_STEP_MODEL_ON = NCTX_STEP;              // 1251..1258: shape/size x neighbour count
static constexpr int CX_STEP_MODEL_BAND = CX_STEP_MODEL_ON + 8;  // 1259..1266: shape/size x neighbour kind
static constexpr int CX_STEP_MODEL_AXIS = CX_STEP_MODEL_BAND + 8;// 1267..1270: kind x same kind
static constexpr int CX_STEP_MODEL_PARAM = CX_STEP_MODEL_AXIS + 4;// 1271..1390: five groups of 24
static constexpr int NCTX_STEP_MODEL = CX_STEP_MODEL_PARAM + 24 * 5;
// Frame-level experimental syntax, from IXR1 in the frame payload.
static constexpr int X_BLOCK=1, X_REPEAT=2, X_LINECODE=4, X_EOB=8, X_EXPLICIT=16, X_MRL=32, X_PALETTE=64, X_DPCM=128;
static constexpr int CX_X_CFL=NCTX_STEP_MODEL, CX_X_REPEAT=CX_X_CFL+8;
static constexpr int CX_X_EOB=CX_X_REPEAT+8, CX_X_EOB_LOW=CX_X_EOB+120;
static constexpr int CX_X_EOB_LEVEL=CX_X_EOB_LOW+40;
static constexpr int CX_X_EXPLICIT=CX_X_EOB_LEVEL+24, CX_X_SLOPE=CX_X_EXPLICIT+8;
static constexpr int NCTX_X_LEGACY=CX_X_SLOPE+24;
static constexpr int CX_N_USE=NCTX_X_LEGACY, CX_N_ID=CX_N_USE+32, CX_N_MRL=CX_N_ID+16;
static constexpr int CX_N_PALETTE=CX_N_MRL+8, CX_N_PAL_LEVEL=CX_N_PALETTE+2;
static constexpr int CX_N_PAL_DIFF=CX_N_PAL_LEVEL+24, CX_N_PAL_MAP=CX_N_PAL_DIFF+48;
static constexpr int CX_N_DPCM=CX_N_PAL_MAP+16, NCTX_X_INTRA=CX_N_DPCM+4;
static constexpr int X_DQ=256, X_COEFF5=512;
static constexpr int CX_N_DQ=NCTX_X_INTRA, CX_N_B5=CX_N_DQ+8;
static constexpr int NCTX_X_V5=CX_N_B5+3*16*6;
static constexpr int X_MRL_MODEL=1024, X_FARONLY=2048, X_IBPONLY=4096, X_IBC=8192;
static constexpr int CX_N_MRL_PEER=NCTX_X_V5, CX_N_MRL_TUPLE=CX_N_MRL_PEER+3, CX_N_MRL_SLOPE=CX_N_MRL_TUPLE+8;
static constexpr int CX_N_IBC=CX_N_MRL_SLOPE+48, CX_N_IBC_DX=CX_N_IBC+4, CX_N_IBC_DY=CX_N_IBC_DX+24;
static constexpr int CX_N_USE6=CX_N_IBC_DY+24, CX_N_ID6=CX_N_USE6+192, NCTX_X_V6=CX_N_ID6+48;
static constexpr int X_IBC_LS=16384, X_IBC_1PX=32768;
static constexpr int CX_N_REFINE=NCTX_X_V6, CX_N_DIAG=CX_N_REFINE+6, NCTX_X=CX_N_DIAG+48;
static constexpr int X_STX=65536, X_TILE=131072, X_DEBLOCK=262144, X_TAIL=524288;
static constexpr int NCTX_R=CX_N_DIAG+48+16+90, CX_R_STX=NCTX_X, CX_R_TAIL=CX_R_STX+16;
static constexpr int X_TXSUB=1<<20, X_IDIF=1<<21;
static constexpr int CX_R9_SUB=NCTX_R, NCTX_R9=CX_R9_SUB+40;
static constexpr int X_AQ=1<<22, X_NEARDIR=1<<23;
static constexpr int CX_R10_AQ=NCTX_R9, CX_R10_NEAR=CX_R10_AQ+12, NCTX_R10=CX_R10_NEAR+4;
static constexpr int X_WIENER=1<<24, X_EDGEPRED=1<<25, X_RU=1<<26, X_MACRO=1<<27, X_SEAM_LAST=1<<28, X_MIX_BANK=1<<29, X_LONG64=1<<30, X_RECT_WIDE=(-2147483647-1);
static constexpr int CX_R11_EP=NCTX_R10, NCTX_R11=CX_R11_EP+12;
static constexpr int CX_R14_MACRO=NCTX_R11, NCTX_R14=CX_R14_MACRO+8, CX_R18_SHAPE=NCTX_R14, NCTX_R18=CX_R18_SHAPE+4;
static constexpr int X_NEW=X_MACRO | X_EDGEPRED | X_AQ | X_NEARDIR | X_TXSUB | X_IDIF | X_MRL | X_PALETTE | X_DPCM | X_DQ | X_COEFF5 | X_IBC | X_MRL_MODEL | X_STX | X_TAIL;
static bool validNext(int x) {
  const bool mode=x & X_MRL_MODEL, far=x & X_FARONLY, ibp=x & X_IBPONLY;
  return (!(x & (X_LONG64|X_RECT_WIDE)) || (x & X_MACRO)) && (!(x & X_SEAM_LAST) || (x & X_TILE)) && (!(x & X_MIX_BANK) || (x & X_RU)) && (!(x & X_RU) || (x & X_WIENER)) && (!(x & X_NEARDIR) || mode) && (!(x & (X_IBC_LS|X_IBC_1PX)) || (x & X_IBC)) && (!mode || (x & X_MRL)) && ((!far && !ibp) || mode) && !(far && ibp);
}
static int contextsFor(int flags, int tools = 0) {
  return (tools & T_STEP_MODEL) ? NCTX_STEP_MODEL : (tools & T_STEP) ? NCTX_STEP :
         (tools & T_RAIL_MODEL) ? NCTX_RAIL_MODEL : tools ? NCTX_RAIL :
         (flags & F_ADAPT) ? NCTX_ADAPT : (flags & F_TEMPLATE_SELECT) ? NCTX_TEMPLATE :
         (flags & F_RECT) ? NCTX_RECT : (flags & F_LOCAL_LINE) ? NCTX_LOCAL :
         (flags & F_REVERSE_COEFF) ? NCTX_REV : NCTX;
}
static bool validFlags(int flags) {
  return !(flags & ~0xffff) && (!(flags & 16) || (flags & 8)) && (!(flags & 8) || (flags & 1)) &&
         (!(flags & F_LOCAL_LINE) || ((flags & 4) && !(flags & 16))) &&
         (!(flags & F_NEAR_COEFF) || (flags & F_REVERSE_COEFF)) &&
         (!(flags & F_RECT) || ((flags & 4) && (flags & F_REVERSE_COEFF) && !(flags & (16 | F_LOCAL_LINE)))) &&
         (!(flags & F_TEMPLATE) || ((flags & F_RECT) && (flags & 256))) &&
         (!(flags & F_TEMPLATE_SELECT) || (flags & F_TEMPLATE)) &&
         (!(flags & F_ADAPT) || (flags & F_TEMPLATE_SELECT));
}
static bool validRail(int flags, int tools) {
  constexpr int both = T_RAIL | T_SHEAR;
  const int options = T_CROSS | T_RAIL_MODEL | T_EXTEND | T_STEP | T_STEP_MODEL;
  const bool known = tools == T_RAIL || ((tools & ~options) == both &&
                                         (!(tools & T_STEP_MODEL) || (tools & T_STEP)));
  return known && (flags & F_TEMPLATE_SELECT) && !(flags & F_ADAPT);
}
static inline int cxMode(int g, int s) { return CX_MODE + (g * NSIZE + s); }
static inline int cxModeId(int g, int s, int b) { return CX_MODEID + (g * NSIZE + s) * 5 + b; }
// 12 slots * 5 = 60 contexts -> 12+60 = 72, exactly CX_SPLIT.
static inline int cxSplit(int s) { return CX_SPLIT + s; }
static inline int cxGeom(int k) { return CX_GEOM + k; }
static inline int cxCbp(int g, int s) { return CX_CBP + (g * NSIZE + s); }
static inline int cxSig(int g, int s, int band) { return CX_SIG + ((g * NSIZE + s) * 6 + band); }
static inline int cxLevel(int band, int n) { return CX_LEVEL + band * 16 + min(15, n); }
static inline int cxLow(int band) { return CX_LOW + band * 24; }
static inline int cxSign(int k) { return CX_SIGN + min(1, k); }

static inline int cxEob(int eb, int bit) { return CX_EOB + eb * 12 + min(11, bit); }
static inline int cxTx(int g, int s) { return CX_TX + (g * NSIZE + s); }

// Committed same-plane geometry on the 4x4 history grid. An absolute Q3
// intercept makes translation independent of the neighbour's leaf size.
struct StepState {
  int globalA = 0;
  uint16_t c0 = 0, c1 = 0;
  int8_t slope = 0;
  uint8_t span = 0, axisPlusOne = 0; // zero span is a step; zero axisPlusOne is unavailable
};

// ------------------------------------------------------------- the picture ---
#include "avm_qm.inc"

static bool validQmProfile(int profile, int d, int flags, int oldQm, int tools) {
  return (profile >= 1 && profile <= 4 && (d == 8 || d == 10) || profile == 5 && d == 10 || profile == 6 && d == 10) &&
         flags == 31493 && oldQm == 2 && tools == 111;
}

#include "activity.hpp"
#include "forward_simd.hpp"
#include "cache.hpp"

#include "long64_basis.inc"
#include "wide_dst.inc"
#include "coarse_guide.inc"
struct Pic {
  int w, h, d, q, flags, qm;
  bool enc;
  int W, H, mx;
  AC io;
  vector<int> src, rec;
  // Only the encoder's syntax replay can reuse reconstructions. Copy in
  // causal order so the probability model cannot see future pixels.
  const int* committed=nullptr;
  void replayBlock(int x,int y,int bw,int bh) {
    for (int j=0;j<bh;++j) {
      size_t at=size_t(y+j)*W+x;
      copy_n(committed+at,bw,rec.data()+at);
    }
  }
  vector<uint8_t> nz;
  array<int, 16> hits{};
  array<int, 6> rectSplits{};
  array<int, 4> templateCounts{}, adaptiveCounts{}; // square eligible/used, then rectangle eligible/used
  array<int, 3> adaptiveTypeCounts{};
  array<int, 6> txCounts{};  // DCT/DST/IDT at 4 and 8, transform branches only
  int railTools;
#include "trellis.inc"
  const int qmProfile;
  int railMirrorTools = 0;    // nonzero only when mirroring the semantic tuple into another rail model
  bool mirrorNear = false;
  int stepMirrorTools = 0;    // nonzero only when switching the step entropy model
  vector<uint8_t> railModeMap;
  vector<StepState> stepModeMap;
  bool extraRailSlope = false, wideRailSlope = false, searchRailTx = false;
  array<int, 6> railCounts{};  // square eligible/used/shear, then rectangle
  array<int, 6> stepCounts{};  // square eligible/used/band, then rectangle
  array<int, 2> railAxes{};
  int stepMode = 2;  // encoder: no proposals / step only / step and band
  bool searchStepCarry = false, extendStep = false, stepLift = false;
  int splits = 0, lines = 0, geomUsed = 0;
  bool proposeRect = true, proposeTemplate = true, proposeAdaptive = true, proposeRail = true;
  bool searchTx = false, rectDiag = false, txDiag = false;
  I codedNz = 0;
  double rectShapeBits = 0, templateBits = 0, adaptiveControlBits = 0, adaptivePayloadBits = 0;
  double railControlBits = 0, railParameterBits = 0, stepControlBits = 0, stepParameterBits = 0;
  bool rd = false, partRd = false, pixelRdoq = false;
  int trial = 3;
  int rdMinLeaf = 4, edgeRd = 0, msRd = 0, edgeRdThreshold = 48;
  int rdLambdaQ8 = 48;  // SSE per bit = q*q*48/256, same scale as legacy mode RD

  static bool envOn(const char* name) {
    const char* v = getenv(name);
    return v && string(v) == "1";
  }
  double rdObjective(I sse, double bits) const {
    return double(sse) + double(q) * q * (rdLambdaQ8 / 256.0) * bits;
  }
#include "linked_grid_rd.inc"
  template<class Err> I multiLoss(int x,int y,int cw,int ch,Err diff) const {
    I se=0,pool=0;
    for (int j=0;j<ch;++j) for (int i=0;i<cw;++i) {
      const size_t k=size_t(y+j)*W+x+i;
      const I d=diff(i,j);
      se+=d*d;
      if (edgeRd) {
        if (i) {
          const int g=abs(src[k]-src[k-1]);
          const I z=d-diff(i-1,j);
          se+=z*z*edgeRd*(g>=edgeRdThreshold?3:g<=8?1:0)/256;
        }
        if (j) {
          const int g=abs(src[k]-src[k-W]);
          const I z=d-diff(i,j-1);
          se+=z*z*edgeRd*(g>=edgeRdThreshold?3:g<=8?1:0)/256;
        }
      }
    }
    if (gridRd) se+=causalGridLoss(x,y,cw,ch,diff);
    if (!msRd) return se;
    I last=0;
    for (int step:{2,4}) {
      I err=0;
      for (int j=0;j<ch;j+=step) for (int i=0;i<cw;i+=step) {
        I d=0; int n=0;
        for (int a=j;a<min(ch,j+step);++a) for (int b=i;b<min(cw,i+step);++b) {d+=diff(b,a);++n;}
        err+=(d*d+n/2)/n;
      }
      if (step==2) last=err; else pool=(3*last+err+2)/4;
    }
    return (se*(256-msRd)+pool*msRd+128)/256;
  }
  I blockSse(int x, int y, int bw, int bh = 0) const {
    if (!bh) bh = bw;
    I se = 0;
    const int cw = std::max(0, std::min(bw, w - x));
    const int ch = std::max(0, std::min(bh, h - y));
    if (msRd || edgeRd || gridRd) return multiLoss(x,y,cw,ch,[&](int i,int j) {
      const size_t k=size_t(y+j)*W+x+i; return I(rec[k]-src[k]);
    });
    if (d==10 && cw>=8 && cw<=64 && ch<=64) {
      static const SpeedSse kernel=chooseSpeedSse();
      const size_t pos=size_t(y)*W+x;
      return (cw==8 && fastPartition && !scalarGuide ? speedSseAvx2 : cw<16 ? speedSseScalar : kernel)(rec.data()+pos,src.data()+pos,cw,ch,W);
    }
    for (int j = 0; j < ch; ++j)
      for (int i = 0; i < cw; ++i) {
        const size_t k = size_t(y + j) * W + x + i;
        const I diff = rec[k] - src[k];
        se += diff * diff;
      }
    return se;
  }

  struct Fit { int16_t a = 0, b = 0; int on = 0; int L = 0, R = 0; };
  vector<Fit> line;
  Fit localLine;
  bool proposeLocalLine = true;

  Pic(int ww, int hh, int dd, int qq, int ff, int qmm, bool ee, V b, int tools = 0, int profile = 0, vector<int>* reuse = nullptr)
      : w(ww), h(hh), d(dd), q(qq), flags(ff), qm(qmm), enc(ee),
        io(ee, move(b), contextsFor(ff, tools)), railTools(tools), qmProfile(profile) {
    ck(w > 0 && h > 0 && w <= 65535 && h <= 65535 && I(w) * h <= 100000000);
    ck(d >= 8 && d <= 16 && d % 2 == 0);
    ck(q >= 1 && q <= 65535);
    ck(qm >= 0 && qm <= 7);
    ck(validFlags(flags) && (railTools == 0 || validRail(flags, railTools)));
    ck(!qmProfile || validQmProfile(qmProfile, d, flags, qm, railTools));
    mx = (1 << d) - 1;
    W = (w + 63) / 64 * 64;
    H = (h + 63) / 64 * 64;
    if (reuse) rec.swap(*reuse);
    rec.assign(size_t(W) * H, (mx + 1) / 2);
    nz.assign(size_t(W / 4 + 1) * (H / 4 + 1), 0);
    if (enc) {
      rd = envOn("IPC1_RD");
      partRd = envOn("IPC1_PART_RD");
      pixelRdoq = envOn("IPC1_PIXEL_RDOQ");
      rectDiag = io.measureCost && envOn("IPC1_RECT_DIAG");
      txDiag = rectDiag && (flags & F_TEMPLATE) && envOn("IPC1_TX_DIAG");
      searchTx = envOn("IPC1_TX_SEARCH");
      if (const char* s = getenv("IPC1_ADAPT_TRIAL")) proposeAdaptive = string(s) != "0";
      if (const char* s = getenv("IPC1_RAIL_TRIAL")) proposeRail = string(s) != "0";
      extraRailSlope = railTools && envOn("IPC1_RAIL_EXTRA_SLOPE");
      wideRailSlope = railTools && envOn("IPC1_RAIL_WIDE_SLOPE");
      searchRailTx = railTools && envOn("IPC1_RAIL_TX_SEARCH");
      if (railTools & T_STEP) if (const char* s = getenv("IPC1_STEP_MODE")) {
        const string selection(s);
        ck(selection == "0" || selection == "1" || selection == "2");
        stepMode = selection[0] - '0';
      }
      extendStep = (railTools & T_STEP_MODEL) && envOn("IPC1_STEP_EXTEND");
      searchStepCarry = extendStep || ((railTools & T_STEP_MODEL) && envOn("IPC1_STEP_CARRY"));
      if (const char* s = getenv("IPC1_RECT_TRIAL")) proposeRect = string(s) != "0";
      if (const char* s = getenv("IPC1_TEMPLATE_TRIAL")) proposeTemplate = string(s) != "0";
      if (getenv("IPC1_TRIAL")) trial = atoi(getenv("IPC1_TRIAL"));
      if (partRd) {
        if (const char* s = getenv("IPC1_MIN_LEAF")) rdMinLeaf = stoi(s);
        ck(rdMinLeaf == 4 || rdMinLeaf == 8 || rdMinLeaf == 16 || rdMinLeaf == 32);
      }
      if (partRd || pixelRdoq || (flags & F_LOCAL_LINE)) {
        if (const char* s = getenv("IPC1_RD_LAMBDA")) rdLambdaQ8 = stoi(s);
        ck(rdLambdaQ8 > 0 && rdLambdaQ8 <= 1024);
      }
      if (const char* s = getenv("IPC1_LOCAL_LINE_TRIAL")) proposeLocalLine = string(s) != "0";
    }
    // 255 = "no decoded mode yet"; the causal neighbour predictor treats it as
    // unavailable.  Sized for the padded plane so mapIdx never runs off the end.
    modeMap.assign(size_t(H / 4 + 1) * (W / 4 + 1), 0xFF);
    if (qmProfile == 6) eefMode.assign(modeMap.size(), 0xFF);
    if ((railTools & T_RAIL_MODEL) || (lumaExperiment && (experiment & X_MRL_MODEL))) railModeMap.resize(modeMap.size(), 0);
    if (railTools & T_STEP_MODEL) stepModeMap.resize(modeMap.size());
  }

  void input(const V& b) {
    int s = d == 8 ? 1 : 2;
    ck(b.size() == size_t(w) * h * s);
    src.assign(size_t(W) * H, (mx + 1) / 2);
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        uint32_t z = getLE(b, (size_t(min(y, h - 1)) * w + min(x, w - 1)) * s, s);
        ck(z <= uint32_t(mx));
        src[size_t(y) * W + x] = int(z);
      }
  }

  inline int ref(int x, int y) const {
    if (x < 0 || y < 0) return linkedSample(linkedFrame,x,y);
    return rec[size_t(y) * W + x];
  }
  inline int anchor(int x, int y) const {
    int a = ref(x, y);
    if (!(flags & 32) || x < 0 || y < 0) return a;
    int l = ref(x - 1, y), t = ref(x, y - 1), th = max(1, q / 2);
    return a + rnd((abs(l - a) <= th ? l - a : 0) + (abs(t - a) <= th ? t - a : 0), 4);
  }
  inline int nbrCtx(int x, int y) const {
    int rw = W / 4 + 1;
    size_t i = size_t(y / 4) * rw + x / 4;
    int l = (x >= 4 && nz[i - 1]) ? 1 : 0;
    int t = (y >= 4 && nz[i - rw]) ? 1 : 0;
    int tl = (x >= 4 && y >= 4 && nz[i - rw - 1]) ? 1 : 0;
    return min(2, l + t + (tl && l ? 1 : 0));
  }
  static inline int sizeCls(int n) { return n == 4 ? 0 : n == 8 ? 1 : n == 16 ? 2 : 3; }

  // ----------------------------------------------------------------- modes ---
  enum { M_DC = 0, M_V, M_H, M_PAETH, M_SMOOTH, M_SMOOTH_V, M_SMOOTH_H,
         M_D45, M_D67, M_D113, M_D135, M_D157, M_D203, M_LINE, M_BOUND,
         M_PLANAR, M_NMODE };
  static const int N_BASIC = 7;      // DC..SMOOTH_H
  static const int N_DIR = 6;        // D45..D203
  static const int FIRST_DIR = M_D45;

  // 0 = from above row, 1 = from left column; index = main + rnd(cross*num, den) * 64
  static constexpr int DIRREF[6] = {0, 0, 0, 0, 1, 1};
  static constexpr int DIRNUM[6] = {64, 65, -65, -64, 65, -64};
  static constexpr int DIRDEN[6] = {64, 64, 64, 64, 64, 64};

  int dcOf(int x, int y, int n) const {
    I s = 0;
    for (int i = 0; i < n; i++) { s += ref(x + i, y - 1); s += ref(x - 1, y + i); }
    return int((s + n) / (2 * n));
  }
  int dirPred(int di, int x, int y, int n, int i, int j) const {
    // main axis length = i for near-horizontal directions (trace along the above
    // row), j for near-vertical ones (trace down the left column).
    int main = DIRREF[di] == 0 ? i : j;
    int cross = DIRREF[di] == 0 ? j : i;
    // DIRNUM/DIRDEN are cot/tan of the angle in Q6: index moves 64 per output row
    // for 45 deg.  idx is the reference-edge index this sample projects onto.
    int idx = main + rnd(I(cross) * DIRNUM[di], DIRDEN[di]);
    idx = clampi(idx, -1, n - 1);
    if (qmProfile == 6) return eefDirSample(x, y, n, DIRREF[di] == 0, EEF_ANGLE[di], idx + 1);
    if (DIRREF[di] == 0) return idx < 0 ? anchor(x - 1, y - 1) : anchor(x + idx, y - 1);
    return idx < 0 ? anchor(x - 1, y - 1) : anchor(x - 1, y + idx);
  }
  // SVT-AV2/AV2 intra edge filter (recon_intra.c:1185-1277): the above / left
  // reference lines of a directional block are low-pass filtered before
  // prediction.  Only qmProfile 6 enables it, and only for luma (the profile is
  // only selected for the Y Pic).  Angles are the six AV2 base directions in
  // DIRNUM order (D45, D67, D113, D135, D157, D203).
  static constexpr int EEF_ANGLE[N_DIR] = {45, 67, 113, 135, 157, 203};
  static int eefStrength(int blkWh, int d, int type) {
    int s = 0;
    if (!type) {
      if (blkWh <= 8) { if (d >= 56) s = 1; }
      else if (blkWh <= 12) { if (d >= 40) s = 1; }
      else if (blkWh <= 16) { if (d >= 40) s = 1; }
      else if (blkWh <= 24) { if (d >= 8) s = 1; if (d >= 16) s = 2; if (d >= 32) s = 3; }
      else if (blkWh <= 32) { if (d >= 1) s = 1; if (d >= 4) s = 2; if (d >= 32) s = 3; }
      else { if (d >= 1) s = 3; }
    } else {
      if (blkWh <= 8) { if (d >= 40) s = 1; if (d >= 64) s = 2; }
      else if (blkWh <= 16) { if (d >= 20) s = 1; if (d >= 48) s = 2; }
      else if (blkWh <= 24) { if (d >= 4) s = 3; }
      else { if (d >= 1) s = 3; }
    }
    return s;
  }
  // 1 when the above or left neighbour leaf used SMOOTH / SMOOTH_V / SMOOTH_H.
  int eefFiltType(int x, int y) const {
    if (eefMode.empty()) return 0;
    auto smooth = [](int m) { return m == M_SMOOTH || m == M_SMOOTH_V || m == M_SMOOTH_H; };
    int a = 0xFF, b = 0xFF;
    if (y >= 4) a = eefMode[mapIdx(W, x, y - 4)];
    if (x >= 4) b = eefMode[mapIdx(W, x - 4, y)];
    return smooth(a) || smooth(b);
  }
  // k = 0 is the shared corner, k = 1..n are the edge samples.  The corner is
  // changed only by the AV2 corner filter (angles strictly inside (90,180) and
  // w+h >= 24); the 5-tap edge kernel leaves position 0 untouched.
  int eefDirSample(int x, int y, int n, bool fromAbove, int angle, int k) const {
    const int d = abs(fromAbove ? angle - 90 : angle - 180);
    const int strength = eefStrength(n + n, d, eefFiltType(x, y));
    const bool cornerFilt = angle > 90 && angle < 180 && 2 * n >= 24;
    const int corner = cornerFilt
        ? (5 * ref(x - 1, y) + 6 * ref(x - 1, y - 1) + 5 * ref(x, y - 1) + 8) >> 4
        : ref(x - 1, y - 1);
    if (k <= 0) return corner;
    const auto raw = [&](int t) {
      if (t <= 0) return corner;
      if (t > n) t = n;
      return fromAbove ? ref(x + t - 1, y - 1) : ref(x - 1, y + t - 1);
    };
    if (!strength) return raw(k);
    int s;  // AV2 kernels: 1 {0,4,8,4,0}, 2 {0,5,6,5,0}, 3 {2,4,4,4,2}
    if (strength == 1) s = 4 * raw(k - 1) + 8 * raw(k) + 4 * raw(k + 1);
    else if (strength == 2) s = 5 * raw(k - 1) + 6 * raw(k) + 5 * raw(k + 1);
    else s = 2 * raw(k - 2) + 4 * raw(k - 1) + 4 * raw(k) + 4 * raw(k + 1) + 2 * raw(k + 2);
    return (s + 8) >> 4;
  }  bool sideOf(int g, int i, int j, int n) const {
    if (g & 1) i = n - 1 - i;
    int boundary = ((g >> 1) & 1) ? n / 2 : i;
    if (g & 4) boundary += (4 * i * (n - 1 - i)) / (n * n / 2 + 1);
    return j < boundary;
  }
  // Fit the two levels of a finite direct boundary mode (IP8Y-v1 mode 9 idea).
  void boundLevels(int x, int y, int n, int g, int& L, int& R) const {
    I sl = 0, sr = 0;
    int nl = 0, nr = 0;
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        int v = src[size_t(y + j) * W + x + i];
        if (sideOf(g, i, j, n)) { sr += v; nr++; } else { sl += v; nl++; }
      }
    L = nl ? int((sl + nl / 2) / nl) : (mx + 1) / 2;
    R = nr ? int((sr + nr / 2) / nr) : (mx + 1) / 2;
  }
  // IP8Y-v1's strict integer half-plane test, on a full 64-column grid.
  static int lineThreshold(int a, int b, int xx) { return a * (63 - xx) + b * xx + 31; }
  int linePred(int x, int y, int i, int j) const {
    if (flags & F_LOCAL_LINE) {
      const int xx = x % 64 + i, yy = y % 16 + j;
      return yy * 63 < lineThreshold(localLine.a, localLine.b, xx) ? localLine.L : localLine.R;
    }
    const Fit& t = line[x / 64];
    int wpx = min(64, W - (x / 64) * 64) - 1;
    int xx = (x % 64) + i;
    int z = (t.a * (wpx - xx) + t.b * xx + wpx / 2) / max(1, wpx);
    return j < z ? t.L : t.R;
  }

  // Least-squares affine (planar) surface fitted to the RECONSTRUCTED causal
  // neighbours: the row above (n samples) plus the column left (n samples), with
  // the corner appearing in both.  A chroma plane is locally close to a plane, so
  // one affine model removes most of the energy a DC predictor leaves behind.
  //
  // Model:  v = a + bx*u + by*w   over u,w in [0, n-1]
  //   above samples give (u, 0, value), left samples give (0, w, value)
  // That design has only two independent non-constant directions, so the normal
  // equations are solved in closed integer form rather than by elimination:
  //   bx = dV/dU over the above row,  by = dV/dW over the left column,
  //   a  = mean(v) - bx*mean(u) - by*mean(w)
  // which is exactly least squares for this separable design and needs no division
  // except by small constants.  All outputs are Q12 fixed point.
  void planarFit(int x, int y, int n, int& A12, int& Bx12, int& By12) const {
    // Above row supplies v(u) at w=0 for u in [0,n-1]; left column supplies v(w)
    // at u=0 for w in [0,n-1].  Least-squares slope of each 1-D line:
    //   slope = (n*sum(i*v) - sum(i)*sum(v)) / (n*sum(i^2) - sum(i)^2)
    // then the intercept from the joint mean.  Exact integer input, Q12 output.
    I su = 0, sv = 0, suv = 0, suu = 0;
    for (int u = 0; u < n; u++) {
      int v = anchor(x + u, y - 1);
      su += u; sv += v; suv += I(u) * v; suu += I(u) * u;
    }
    I sw = 0, tw = 0, swv = 0, sww = 0;
    for (int w = 0; w < n; w++) {
      int v = anchor(x - 1, y + w);
      sw += w; tw += v; swv += I(w) * v; sww += I(w) * w;
    }
    I dU = n * suu - su * su;
    I dW = n * sww - sw * sw;
    Bx12 = dU ? int((n * suv - su * sv) * 4096 / dU) : 0;
    By12 = dW ? int((n * swv - sw * tw) * 4096 / dW) : 0;
    // Joint intercept: fit a = mean(v) - bx*mean(u) - by*mean(w) over all 2n samples
    // (the corner sample (0,0) is shared and appears twice, which is harmless).
    I sumV = sv + tw;                              // 2n values
    I meanV12 = sumV * 4096 / (2 * n);
    I meanU12 = (I(n - 1) * 4096 * 4) / 8;         // mean of 0..n-1 = (n-1)/2, Q12
    I meanW12 = meanU12;
    A12 = int(meanV12 - (Bx12 * meanU12) / 4096 - (By12 * meanW12) / 4096);
  }
  struct Plane3 { int A, Bx, By; };
  int planarPred(const Plane3& p, int i, int j) const {
    const I v = p.A + I(p.Bx) * i + I(p.By) * j;
    return clampi(int((v + 2048) / 4096), 0, mx);
  }
  int pred(int mode, int x, int y, int n, int i, int j, int dc, int g, int L, int R,
           const Plane3& plane = {0, 0, 0}) const {
    switch (mode) {
      case M_DC: return dc;
      case M_V: return anchor(x + i, y - 1);
      case M_H: return anchor(x - 1, y + j);
      case M_PAETH: {
        int top = anchor(x + i, y - 1), left = anchor(x - 1, y + j), tl = anchor(x - 1, y - 1);
        int a = abs(top - tl), b = abs(left - tl), c = abs(top + left - 2 * tl);
        return a <= b && a <= c ? top : (b <= c ? left : top + left - tl);
      }
      case M_SMOOTH: {
        int top = anchor(x + i, y - 1), left = anchor(x - 1, y + j);
        int tr = anchor(x + n - 1, y - 1), bl = anchor(x - 1, y + n - 1);
        int wx = SWALL[SWOFF[n] + i], wy = SWALL[SWOFF[n] + j];
        I s = I(top) * (255 - wx) * (255 - wy) + I(tr) * wx * (255 - wy) +
              I(bl) * (255 - wx) * wy + I(left) * wx * wy;
        return int((s + 65025 / 2) / 65025);
      }
      case M_SMOOTH_V: {
        int top = anchor(x + i, y - 1), bl = anchor(x - 1, y + n - 1);
        int wy = SWALL[SWOFF[n] + j];
        return rnd(I(top) * (255 - wy) + I(bl) * wy, 255);
      }
      case M_SMOOTH_H: {
        int left = anchor(x - 1, y + j), tr = anchor(x + n - 1, y - 1);
        int wx = SWALL[SWOFF[n] + i];
        return rnd(I(left) * (255 - wx) + I(tr) * wx, 255);
      }
      case M_LINE: return linePred(x, y, i, j);
      case M_BOUND: return sideOf(g, i, j, n) ? R : L;
      case M_PLANAR: return planarPred(plane, i, j);
      default: return dirPred(mode - FIRST_DIR, x, y, n, i, j);
    }
  }

  // --------------------------------------------------------------- geometry ---
  void lineHeader(int x) {
    Fit t;
    int wpx = min(64, W - x);
    int rows = min(64, H);
    if (enc) {
      vector<int> p(wpx, 0);
      for (int i = 0; i < wpx; i++) {
        int best = -1, bp = 0;
        for (int j = 1; j < rows; j++) {
          int v = abs(src[size_t(j) * W + x + i] - src[size_t(j - 1) * W + x + i]);
          if (v > best) { best = v; bp = j; }
        }
        p[i] = bp;
      }
      int den = max(1, wpx - 1), k = min(16, wpx);
      vector<int> a(k), b(k);
      for (int i = 0; i < k; i++) { a[i] = p[i]; b[i] = p[wpx - k + i]; }
      sort(a.begin(), a.end());
      sort(b.begin(), b.end());
      int slope = b[k / 2] - a[k / 2];
      t.a = int16_t(clampi(a[k / 2] - rnd(I(slope) * 8, max(1, wpx - 16)), 0, 255));
      t.b = int16_t(clampi(b[k / 2] + rnd(I(slope) * 8, max(1, wpx - 16)), 0, 255));
      I lo = 0, hi = 0;
      int n0 = 0, n1 = 0, ok = 0;
      for (int i = 0; i < wpx; i++) {
        int z = (t.a * (den - i) + t.b * i + den / 2) / den;
        ok += abs(z - p[i]) <= 1;
        for (int j = 0; j < rows; j++) {
          int v = src[size_t(j) * W + x + i];
          if (j < z) { lo += v; n0++; } else { hi += v; n1++; }
        }
      }
      int L = n0 ? int((lo + n0 / 2) / n0) : (mx + 1) / 2;
      int R = n1 ? int((hi + n1 / 2) / n1) : (mx + 1) / 2;
      t.L = L;
      t.R = R;
      t.on = wpx >= 16 && ok * 4 >= 3 * wpx && abs(R - L) > max(q, mx / 64) ? 1 : 0;
    }
    io.bucket = 1; t.on = io.bit(cxGeom(0), t.on);
    if (t.on) {
      ++lines;
      t.a = int16_t(io.fixed(cxGeom(1), 8, t.a));
      t.b = int16_t(io.fixed(cxGeom(2), 8, t.b));
      t.L = io.fixed(cxGeom(3), d, t.L);
      t.R = io.fixed(cxGeom(4), d, t.R);
    } else { t.L = t.R = (mx + 1) / 2; }
    line[x / 64] = t;
  }

  // Propose a two-color half-plane on source chroma only. The peak-gradient
  // gate bounds the work on flat or irregular stripes; per-column prefix
  // sums let us fit all 16x16 endpoint pairs in the same fixed geometry that
  // the decoder uses. Neither the gate nor the fit is part of the syntax.
  Fit fitLocalLine(int x, int y) const {
    const int cw = min(64, w - x), ch = min(16, h - y);
    if (cw < 8 || ch < 3) return {};
    const int edgeFloor = max(1 << (d - 8), q / 8);
    int prefix[64][17], peakY[64];
    int sum = 0, strong = 0;
    I energy = 0;
    for (int i = 0; i < cw; ++i) {
      int peak = 0, where = 0, prev = 0;
      prefix[i][0] = 0;
      for (int j = 0; j < ch; ++j) {
        const int v = src[size_t(y + j) * W + x + i];
        prefix[i][j + 1] = prefix[i][j] + v;
        energy += I(v) * v;
        if (j && abs(v - prev) > peak) { peak = abs(v - prev); where = j; }
        prev = v;
      }
      sum += prefix[i][ch];
      peakY[i] = peak >= edgeFloor ? where : -16;
      strong += peak >= edgeFloor;
    }
    if (strong * 3 < cw) return {};
    const int count = cw * ch, dc = rnd(sum, count);
    const I flat = energy - 2 * I(dc) * sum + I(dc) * dc * count;
    I best = flat * 3 / 4;
    Fit fit;
    for (int a = 0; a < 16; ++a) for (int b = 0; b < 16; ++b) {
      int n0 = 0, s0 = 0, match = 0;
      for (int i = 0; i < cw; ++i) {
        const int rows = min(ch, (lineThreshold(a, b, i) + 62) / 63);
        n0 += rows;
        s0 += prefix[i][rows];
        match += abs(peakY[i] - rows) <= 1;
      }
      const int n1 = count - n0, s1 = sum - s0;
      if (match * 3 < cw || n0 < cw / 2 || n1 < cw / 2) continue;
      const int L = rnd(s0, n0), R = rnd(s1, n1);
      if (abs(L - R) < max(2 << (d - 8), q / 3)) continue;
      const I err = energy + I(L) * (I(L) * n0 - 2 * s0) + I(R) * (I(R) * n1 - 2 * s1);
      if (err < best) {
        best = err;
        fit = {int16_t(a), int16_t(b), 1, L, R};
      }
    }
    return fit;
  }

  // -------------------------------------------------------------- transform ---
  static void txMats(int n, int type, const int** Cf, const int** Ci) {
    if (type == 1 && n <= 8) { *Cf = n == 4 ? DST4 : DST8; *Ci = n == 4 ? IDST4 : IDST8; return; }
    if (type == 2 && n <= 8) { *Cf = n == 4 ? IDT4 : IDT8; *Ci = n == 4 ? IIDT4 : IIDT8; return; }
    *Cf = n == 4 ? DCT4 : n == 8 ? DCT8 : n == 16 ? DCT16 : DCT32;
    *Ci = n == 4 ? IDCT4 : n == 8 ? IDCT8 : n == 16 ? IDCT16 : IDCT32;
  }
  static bool txValid(int n, int type) { return type == 0 || n <= 8; }
  void qsFor(int bw, int bh, int* qs) const {
    int b = q;
    for (int v = 0; v < bh; v++)
      for (int u = 0; u < bw; u++) {
        // 16 is the flat baseline.  qm selects how hard high frequencies are
        // penalised; the slope is normalised by the block size so the same qm
        // means roughly the same perceptual sharpness at every block size.
        int f = v + u, mx2 = bw + bh - 2;
        int m = 16;
        switch (qm) {
          case 0: m = 16; break;                          // flat
          case 1: m = 16 + f / 2; break;                  // gentle
          case 2: m = 16 + f; break;                      // moderate
          case 3: m = 16 + 2 * f; break;                  // steep
          case 4: m = 16 + (4 * f * 16) / max(1, mx2); break;   // normalised x4
          case 5: m = 16 + (8 * f * 16) / max(1, mx2); break;   // normalised x8
          case 6: m = 16 + (16 * f * 16) / max(1, mx2); break;  // normalised x16
          default: m = 16 + (24 * f * 16) / max(1, mx2); break; // x24
        }
        qs[v * bw + u] = max(1, (b * m + 8) / 16);
      }
  }
  void qsFor(int n, int* qs) const { qsFor(n, n, qs); }
  void leafSteps(int bw, int bh, int type, int* qs) const {
    if (!qmProfile || type != 0) { qsFor(bw, bh, qs); return; }
    // Packed AVM layout, indexed by log2(width/4), log2(height/4).
    static constexpr uint16_t offsets[4][4] = {
      {0,1360,2704,3344}, {1392,16,1424,2832}, {2768,1552,80,1680}, {3472,3088,2192,336}
    };
    const int plane = (qmProfile - 1) & 1;
    // Profile 6 = profile 5 quantisation plus AV2 intra edge filtering.
    const uint8_t* weight = (qmProfile == 5 || qmProfile == 6 ? ngQm3 : (qmProfile <= 2 ? ngQm4 : ngQm8)[plane]) +
                            offsets[sizeCls(bw)][sizeCls(bh)];
    // InkPlane's q remains in residual-sample units. No AV2 qindex, scale,
    // quantizer, coefficient syntax or mask. The same Q5 weights are used by
    // scalar forward rounding, real RDO coefficient trials, and dequantization.
    for (int i = 0; i < bw * bh; ++i) qs[i] = max(1, (q * int(weight[i]) + 16) >> 5);
  }
  void fwdTx(int bw, int bh, int type, const int* res, int* co, const int* qs, I* unrounded = nullptr) const {
    const int *horizontal, *vertical, *unused;
    txMats(bw, type, &horizontal, &unused);
    if (bh == bw) vertical = horizontal;
    else txMats(bh, type, &vertical, &unused);
    const auto transform = [&](auto dot) {
      int t[32 * 32];
      for (int j = 0; j < bh; ++j)
        for (int u = 0; u < bw; ++u)
          t[u * bh + j] = int(dot(horizontal + u * bw, res + j * bw, bw));
      for (int v = 0; v < bh; ++v)
        for (int u = 0; u < bw; ++u) {
          const I a = dot(vertical + v * bh, t + u * bh, bh);
          const int idx = v * bw + u;
          if (unrounded) unrounded[idx] = a;
          co[idx] = rnd(a, I(IPC1_NORM) * qs[idx]);
        }
    };
#include "forward.inc"
    {
      transform([](const int* a, const int* b, int n) {
        I sum = 0;
        for (int i = 0; i < n; ++i) sum += I(a[i]) * b[i];
        return sum;
      });
    }
  }
  void fwdTx(int n, int type, const int* res, int* co, const int* qs, I* unrounded = nullptr) const {
    fwdTx(n, n, type, res, co, qs, unrounded);
  }
  // 2-D inverse.  With Cf = 128*B (B orthonormal) the forward transform is
  // co = Cf * res * Cf^T / 16384, so the inverse is
  // res = Ci * co * Ci^T / 16384  with Ci = round(16384 * Cf^-1) = 128*B^T.
  // Pass 1 left-multiplies by Ci, pass 2 right-multiplies by Ci^T; the two /128
  // divisions together supply the /16384.
#include "inverse.inc"

  void invTx(int bw, int bh, int type, const int* co, int* out) const {
    const int *horizontal, *vertical, *unused;
    txMats(bw, type, &unused, &horizontal);
    if (bh == bw) vertical = horizontal;
    else txMats(bh, type, &unused, &vertical);
    if (d == 10 && type == 0 && inverseDct10(bw, bh, co, out, vertical)) return;
    // Same two rounded sums, omitting zero terms. Sparse trial residuals are
    // common in chroma and otherwise pay for a dense inverse on every proposal.
    int nzV[32 * 32], nzValue[32 * 32], offsets[33]{}, columns[32];
    int nnz = 0, nc = 0;
    for (int u = 0; u < bw; ++u) {
      for (int v = 0; v < bh; ++v) if (int a = co[v * bw + u]) {
        nzV[nnz] = v;
        nzValue[nnz++] = a;
      }
      offsets[u + 1] = nnz;
      if (offsets[u] != nnz) columns[nc++] = u;
    }
    if (!nnz) {
      fill_n(out, bw * bh, 0);
      return;
    }
    for (int j = 0; j < bh; ++j) {
      int t[32];
      for (int k = 0; k < nc; ++k) {
        const int u = columns[k];
        I a = 0;
        for (int z = offsets[u]; z < offsets[u + 1]; ++z) a += I(vertical[j * bh + nzV[z]]) * nzValue[z];
        t[k] = rnd(a, 128);
      }
      for (int i = 0; i < bw; ++i) {
        I a = 0;
        for (int k = 0; k < nc; ++k) a += I(t[k]) * horizontal[i * bw + columns[k]];
        out[j * bw + i] = rnd(a, 128);
      }
    }
  }
  void invTx(int n, int type, const int* co, int* out) const { invTx(n, n, type, co, out); }

  // ------------------------------------------------------------- leaf coding ---
  // Rate model that mirrors the actual coder closely enough for decisions: cost of
  // coding a coefficient level `m` at zigzag position k, in 1/64 bit units.
  // It is only used by the encoder's decisions; the decoder never calls it.
  static int rateSig(int k, int n) { return 64 * 2; }                 // ~2 bits
  static int rateLevel(int a) {
    int lg = 0;
    while ((1u << (lg + 1)) <= unsigned(a)) ++lg;
    return 64 * (2 * lg + max(0, lg - 1) + 1) / 2;                    // unary prefix + suffix + sign
  }
  static int rateLast(int k, int last, int n) { return k < last ? 64 * 2 : 0; }
  // Approximate bit cost of a whole coefficient vector (encoder decision only).
  int coefRate(int n, const int* co) const {
    const uint16_t* zz = n == 4 ? ZZ4 : n == 8 ? ZZ8 : n == 16 ? ZZ16 : ZZ32;
    int last = -1;
    for (int k = 0; k < n * n; k++) if (co[zz[k]]) last = k;
    if (last < 0) return 64 * 2;
    int r = 64 * 2;
    for (int k = 0; k <= last; k++) {
      int a = abs(co[zz[k]]);
      if (a) r += rateSig(k, n) + rateLevel(a);
      r += rateLast(k, last, n);
    }
    return r;
  }

  // RDOQ: decide per coefficient whether zeroing it is worth the distortion.
  // Walks the zigzag from the last non-zero backwards and, for each level, tests
  // {level, 0} against the full reconstructed block SSE and the real rate model.
  // The threshold form is the classic Lagrangian test with lambda = 3*q^2/64 in the
  // same units as the coder's decision rule.
  void rdoq(int n, int* co, const int* qs) const {
    if (!rd) return;
    const uint16_t* zz = n == 4 ? ZZ4 : n == 8 ? ZZ8 : n == 16 ? ZZ16 : ZZ32;
    int last = -1;
    for (int k = 0; k < n * n; k++) if (co[zz[k]]) last = k;
    if (last <= 0) return;                       // DC-only or empty: nothing to prune
    // Units: distortion is summed squared error on the RESIDUAL samples; rate is in
    // 1/64 bit.  J = SSE*16 + q^2*3*bits  (matching the mode decision), so the
    // per-coefficient threshold compares d(SSE)*16 against q^2*3*d(bits).
    I lam = I(q) * q * 3;
    for (int k = last; k >= 1; k--) {
      int idx = zz[k];
      int v = co[idx];
      if (!v) continue;
      int kept[32 * 32];
      memcpy(kept, co, sizeof(int) * n * n);
      int rv = rateSig(k, n) + rateLevel(abs(v));
      int out1[32 * 32];
      invTx(n, 0, kept, out1);
      co[idx] = 0;
      int out0[32 * 32];
      invTx(n, 0, co, out0);
      I d1 = 0, d0 = 0;
      for (int i = 0; i < n * n; i++) {
        d1 += I(out1[i]) * out1[i];
        d0 += I(out0[i]) * out0[i];
      }
      // dropping this coefficient saves rv/64 bit and costs (d0-d1) residual SSE.
      // J = SSE*16 + q^2*3*bits, so keep the zero iff the SSE penalty is cheaper
      // than the rate saved.  NOTE: co already holds the zero at this point.
      I cost = (d0 - d1) * 16;                   // >0: zeroing increased SSE
      I gain = I(q) * q * 3 * rv / 64;
      if (cost > gain) { /* keep the zero */ } else { co[idx] = kept[idx]; }
    }
  }

  int codeMagnitude(int a, int band, uint32_t hint=0) {
    int lg = 0;
    if (enc) {
      ck(a > 0 && a < (1 << 22));
      while ((1u << (lg + 1)) <= unsigned(a)) ++lg;
    }
    io.bucket = B_LEVEL;
    int nb = 0;
    while (hint ? io.richBit(cxLevel(band,nb),nb<lg,hint) : io.bit(cxLevel(band,nb),nb<lg)) ck(++nb < 22);
    io.bucket = B_LOW;
    return (1 << nb) + (nb ? (hint ? io.richFixed(cxLow(band),nb,a,hint) : io.fixed(cxLow(band),nb,a)) : 0);
  }

  int signedLevel(int a, int sign, int qs) const {
    I dequant = I(a) * qs;
    ck(a > 0 && a < (1 << 22) && dequant < (1 << 23));
    return int(sign ? -dequant : dequant);
  }

  // Reverse zigzag makes the high-frequency spatial neighbours available when
  // coding the next base level. This is an IPC1 binary model, not AV2 syntax.
  int eobPrefix(int s,int g) const {
    return (experiment & X_EOB) ? CX_X_EOB+10*(s*3+g) : CX_REV_EOB_PREFIX+10*s;
  }
  int eobLow(int s) const { return ((experiment & X_EOB) ? CX_X_EOB_LOW : CX_REV_EOB_LOW)+10*s; }
  int finalLevelCtx(int k,int area,int s,int base) const {
    if (!(experiment & X_EOB)) return base;
    const int p = k==0 ? 0 : k < area/8 ? 1 : k < area/4 ? 2 : 3;
    return CX_X_EOB_LEVEL+3*(4*(s>=2)+p);
  }
  // AVM txb_common.h uses committed above/left DC signs for TXB context.
  // This codec also stores two bits of activity and never reads future TXBs.
  vector<uint8_t> txbHistory;
  int txbActivity=0,txbDC=0,txbHave=0;
  void startTxbContext(int x,int y,int bw,int bh) {
    txbActivity=txbDC=txbHave=0;
    if (x<0 || y<0) return;
    if (txbHistory.empty()) txbHistory.resize(modeMap.size());
    int activity=0,d=0,n=0;
    const auto add=[&](int u,int v) {
      const int c=txbHistory[mapIdx(W,u,v)];
      if (!c) return;
      activity+=(c-1)>>2; d+=((c-1)&3)-1; ++n;
    };
    if (y) for (int i=0;i<bw;i+=4) add(x+i,y-4);
    if (x) for (int j=0;j<bh;j+=4) add(x-4,y+j);
    txbActivity=n?rnd(activity,n):0;
    txbDC=d<0?-1:d>0?1:0;
    txbHave=n!=0;
  }
  void saveTxbContext(int x,int y,int w,int h,int level,int active) {
    if (x<0 || y<0) return;
    const uint8_t code=uint8_t(2+(level>0)-(level<0)+4*active);
    for (int j=0;j<h;j+=4) for (int i=0;i<w;i+=4)
      txbHistory[mapIdx(W,x+i,y+j)]=code;
  }
  template<bool fast> void codeReverseCoeff(int bw, int bh, int s, int g, const uint16_t* zz, int last, int* co, const int* qs, bool dq) {
    io.bucket = B_EOB;
    const int maxGroup = 4 + 2 * s - (bw != bh);  // log2(area) for the supported shapes
    const bool rich=!fast && ((io.richMode && io.richMode!=3) || (io.mirror && io.mirror->richMode && io.mirror->richMode!=3));
    const uint32_t shape=unsigned(bw==bh?0:bw>bh?1:2);
    AC* modelIO=io.richMode ? &io : io.mirror;
    const int spectral=rich && modelIO ? modelIO->spectral : 0;
    uint8_t* prev=spectral==2?modelIO->oldBands[12*int(groupMacro)+3*s+shape].data():nullptr;
    const unsigned family=spectral?unsigned(groupMacro):0u;
    const bool spatial=spectral==3;
    const int most=spatial?txbActivity:prev?min(2,int(prev[1])+int(prev[bw])):0;
    const uint32_t eobHint=1u+shape+3u*g+9u*s+36u*(family+2u*most);
    int group = 0;
    while (group < maxGroup && (rich ? io.richBit(eobPrefix(s,g)+group,(last+1)>=(2<<group),eobHint)
                                     : io.bit(eobPrefix(s,g)+group,(last+1)>=(2<<group)))) ++group;
    AC* ends=io.boundary?&io:io.mirror;
    if (ends && ends->boundary && group<maxGroup) {
      ends->suffix=1;
      ends->groupBase=1<<group;
    }
    const int low = group < maxGroup ? (rich ? io.richFixed(eobLow(s),group,last+1,eobHint+37u)
                                               : io.fixed(eobLow(s),group,last+1)) : 0;
    if (ends && ends->boundary) ends->suffix=0;
    last = (1 << group) + low - 1;

    const int widthShift = sizeCls(bw)+2;
    uint8_t levels[32 * 32]{};  // clipped absolute levels, visited positions only
    int8_t signs[32 * 32];
    if (rich) std::fill_n(signs,bw*bh,0);
    AC* adaptive=fast?nullptr:io.stepSyntax==3 ? &io : io.mirror;
    if (adaptive && adaptive->stepSyntax!=3) adaptive=nullptr;
    int run=0,state=0,nonzero=0;
    int rowEnergy[32]{},colEnergy[32]{};
    uint8_t magnitudes[1024];
    int mass=0;
    if (adaptive && adaptive->gradient) fill_n(magnitudes,bw*bh,uint8_t(0));
    const int blockBand=(last<max(bw,bh)/2?0:last<max(bw,bh)?1:last<bw*bh/4?2:3);
    const bool model=modeledResidual();
    const int step = (flags & F_NEAR_COEFF) ? 1 : 2;
    for (int k = last; k >= 0; --k) {
      const int idx = zz[k];
      const int u = idx & (bw-1), v = idx >> widthShift;
      const int diag = u + v;
      const int band = diag <= 3 ? diag : diag <= 5 ? 4 : diag <= 8 ? 5 : diag <= 12 ? 6 : 7;
      // Write the same decisions with the same context layout; bit2048
      // only changes which causal axial magnitudes feed the context.
      const auto energy = [&](int delta) {
        return min(4, (u + delta < bw ? levels[idx + delta] : 0)
                             + (v + delta < bh ? levels[idx + delta * bw] : 0)
                             + (u + 1 < bw && v + 1 < bh ? levels[idx + bw + 1] : 0));
      };
      const int base = CX_REV_BASE + ((s >= 2 ? 8 : 0) + band) * 15;
      const int ctx = model ? modeledBase(u,v,bw,bh,band,[&](int p){return int(levels[p]);})
                           : k==last ? finalLevelCtx(k,bw*bh,s,base) : base + energy(step) * 3;
      const int alt = mirrorNear ? base + energy(3 - step) * 3 : ctx;
      const int srcLevel = co[idx], a = abs(srcLevel);
      const int right=rich && u+1<bw?levels[idx+1]:0,down=rich && v+1<bh?levels[idx+bw]:0;
      const int flat=int(!u || !v), hot=right+down;
      const int shapeSig=(shape==2?2:shape==1?1:0);
      const unsigned lastBand=spatial ? unsigned(txbActivity) : prev?min(2,int(prev[idx])):0u;
      const unsigned familyActivity=family+2u*lastBand;
      if (adaptive) {
        const int density=min(7,16*nonzero/(last-k+4));
        const int freq=min(7,(u*32/bw+v*32/bh)/4);
        const int near=min(3,hot+int(u+1<bw && v+1<bh && levels[idx+1+bw]));
        const int a=u+2<bw ? levels[idx+2] : 0;
        const int b=v+2<bh ? levels[idx+2*bw] : 0;
        const int along=u>v ? right : down, across=u>v ? down : right;
        const int radial=u>v ? a : b, lateral=u>v ? b : a;
        adaptive->axisState=min(3,along)+4*(min(3,across)+4*(min(3,radial)+4*(min(3,lateral)+4*flat)));
        adaptive->bandState=density+8*(freq+8*(near+4*(flat+2*int(run!=0))));
        if (adaptive->projected) {
          // Directional spectrum: decay of large levels along either
          // frequency axis and the distance from the diagonal scan tail.
          const int er=min(7,rowEnergy[v]),ec=min(7,colEnergy[u]);
          const int lo=min(er,ec),hi=max(er,ec);
          if (adaptive->continuation) {
            // A point has broad support. A line continues along a narrow
            // spectral ridge. Every tested neighbour precedes k in reverse.
            const int a1=u*32/bw,b1=v*32/bh;
            const int hi1=max(a1,b1),lo1=min(a1,b1);
            const int sector=lo1==0 ? 0 : lo1*4<=hi1 ? 1 : lo1*2<=hi1 ? 2 : 3;
            const int leg=hi1==0 ? 0 : 1+hi1/4;
            adaptive->posCtx=sector+4*(leg+9*int(max(bw,bh)>=16));
            const auto occupied=[&](int i,int j) {
              return i>=0 && j>=0 && i<bw && j<bh && levels[j*bw+i]!=0;
            };
            const int cone=occupied(u+1,v+1)+occupied(u-1,v+2)+occupied(u+2,v-1);
            const int same=occupied(u+1,v-1)+occupied(u-1,v+1);
            const int local=occupied(u+1,v)+occupied(u,v+1);
            adaptive->ridgeCtx=local+3*(same+2*(cone+4*min(2,run)));
            if (adaptive->gradient) {
              // Unvisited slots are zero even when recoding an existing
              // stream whose entire coefficient array is already known.
              const auto level=[&](int i,int j) {
                return i>=0 && j>=0 && i<bw && j<bh ? int(magnitudes[j*bw+i]) : 0;
              };
              adaptive->adjacent=level(u+1,v)+level(u,v+1);
              adaptive->localMass=adaptive->adjacent+level(u+1,v+1)+level(u+1,v-1)+level(u-1,v+1)+
                  level(u+2,v)+level(u,v+2)+level(u-1,v+2)+level(u+2,v-1);
              adaptive->outerMass=level(u+2,v+1)+level(u+1,v+2);
              adaptive->meanLevel=mass/(nonzero+1);
              adaptive->guideMass=adaptive->guided ? adaptive->guide[idx] : 0;
            }
          }
          if (adaptive->ranked) {
            const int major=u>v ? ec : er,minor=u>v ? er : ec;
            const int distance=min(3,run);
            const int edge=(u==0 || v==0)+2*int(u+v<=3);
            if (adaptive->extent>=0) {
              const int val=idx?abs(adaptive->aux[idx]):0;
              adaptive->sub=(val>0)+(val>1)+(val>3)+(val>7)+(val>15)+(val>31);
              adaptive->zone=(diag>2)+(diag>6)+(diag>14)+(diag>24)+5*flat;
            }
            if (adaptive->guided) {
              const int z=adaptive->guide[idx];
              const int strength=(z>0)+(z>1)+(z>3)+(z>7)+(z>15);
              adaptive->finger=idx ? 1+strength+6*(min(3,diag/3)+4*flat) : 0;
            } else adaptive->finger=0;
            adaptive->lineEnergy=major+8*(minor+8*(distance+4*(edge+4*int(groupMacro))));
          }
          adaptive->stripe=hi+8*(lo+8*(min(3,min(u,v))+4*int(groupMacro)));
          const int d=min(7,int(8*k/(last+1)));
          adaptive->shell=d+8*(min(7,(last*8)/(bw*bh))+8*(min(3,diag)+4*int(groupMacro)));
        }
      }
      const uint32_t hint=spatial
        ? 1u+flat+2u*(int(run!=0)+2u*(blockBand+4u*(int(s>=2)+2u*familyActivity)))
        : 1u+flat+2u*(min(3,run)+4u*(blockBand+4u*(shapeSig+3u*(s>=2))))+192u*familyActivity;
      const uint32_t lh=1u+int(k==last)+2u*(flat+2u*(blockBand+4u*min(2,hot/2)))+48u*familyActivity;
      io.bucket = B_SIG;
      if (k != last && !(rich ? io.richBit(ctx,a!=0,hint,alt) : io.bit(ctx,a!=0,alt))) {
        if (dq) state=nextQuantState(state,0);
        run=min(3,run+1);
        continue;
      }
      io.bucket = B_LEVEL;
      int m = 1;
      if (rich ? io.richBit(ctx+1,a>1,lh,alt+1) : io.bit(ctx+1,a>1,alt+1)) {
        m = 2;
        if (rich ? io.richBit(ctx+2,a>2,lh,alt+2) : io.bit(ctx+2,a>2,alt+2)) {
          if (rangeTail()) m=extendedTail(a,tailContext(bw,bh,u,v,band,idx,levels),min(5,band));
          else if (io.richMode==2) m=3+io.riceTail(enc?a-3:0,band,hot);
          else if (io.mirror && io.mirror->richMode==2) {
            AC* dest=io.mirror; io.mirror=nullptr;
            m=2+codeMagnitude(a-2,min(5,band));
            io.mirror=dest; dest->riceTail(m-3,band,hot);
          } else m=2+codeMagnitude(a-2,min(5,band),rich?1u+flat+2u*(min(3,hot/2)+4u*(band<2)):0);
        }
      }
      io.bucket = B_SIGN;
      const int rs=right ? signs[idx+1]:0,ds=down ? signs[idx+bw]:0;
      const uint32_t sh=spatial && !idx
        ? unsigned(160+txbDC+1+3*(int(m>1)+2*(txbHave+2*int(groupMacro))))
        : unsigned((rs+1)+3*(ds+1)+9*(min(3,band)+4*(flat+2*(m>1))));
      if (adaptive) {
        ++nonzero;
        const int r2=u+2<bw?signs[idx+2]:0,d2=v+2<bh?signs[idx+2*bw]:0;
        const int rd=u+1<bw && v+1<bh?signs[idx+1+bw]:0;
        adaptive->signState=rs+1+3*(ds+1+3*(r2+1+3*(d2+1+3*(rd+1+3*(flat+2*int(m>1))))));
      }
      int sign=enc && srcLevel<0;
      if (!io.projected && !io.swift.defer) {
        if (io.mirror && io.mirror->projected) sign=io.richCore(cxSign(idx),srcLevel<0,sh);
        else sign=rich ? io.richBit(cxSign(idx),srcLevel<0,sh) : io.bit(cxSign(idx),srcLevel<0);
      }
      if (rich) signs[idx]=int8_t(sign ? -1 : 1);
      run=0;
      if (dq) {
        const I scaled=latticeMagnitude(state,m,qs[idx]);
        ck(scaled < (1 << 23));
        co[idx]=int(sign ? -scaled : scaled);
        state=nextQuantState(state,m);
      } else co[idx] = signedLevel(m, sign, qs[idx]);
      levels[idx] = uint8_t(min(model ? 5 : 3, m));
      if (adaptive && adaptive->projected) {
        rowEnergy[v]+=min(7,m); colEnergy[u]+=min(7,m);
        if (adaptive->gradient) {
          magnitudes[idx]=uint8_t(min(64,m));
          mass+=min(2047,m);
        }
      }
    }
    if (prev) copy_n(levels,bw*bh,prev);
  }

  static const uint16_t* scanOf(int n) {
    return n == 4 ? ZZ4 : n == 8 ? ZZ8 : n == 16 ? ZZ16 : ZZ32;
  }

  static const uint16_t* scanOf(int bw, int bh) {
    if (bw == bh) return scanOf(bw);
    // Identical diagonal parity to the square scan, bounded by each axis.
    // Six static shapes: H8,V8,H16,V16,H32,V32. H means top/bottom split.
    static const auto scans = [] {
      array<array<uint16_t, 512>, 6> tables{};
      for (int s = 1; s <= 3; ++s) for (int axis = 0; axis < 2; ++axis) {
        const int n = 4 << s, w = axis ? n / 2 : n, h = axis ? n : n / 2;
        auto& zz = tables[2 * (s - 1) + axis];
        int pos = 0;
        for (int d = 0; d < w + h - 1; ++d) {
          const int lo = max(0, d - w + 1), hi = min(d, h - 1);
          for (int p = lo; p <= hi; ++p) {
            const int v = d % 2 ? hi + lo - p : p;
            zz[pos++] = uint16_t(v * w + d - v);
          }
        }
      }
      return tables;
    }();
    return scans[2 * (sizeCls(max(bw, bh)) - 1) + (bw < bh)].data();
  }

  // Shared writer/reader, including CBP. On return co holds dequantized
  // coefficients. No prediction history is changed by this function.
#include "group_ac.inc"
#include "prefix_sign.inc"
#include "projected_sign.inc"
  // Quantized spectral fingerprint of the same color boundary, or of
  // the nearest complete translated blocks. Only committed samples enter.
  void motifSpectrum(AC& ac,int x,int y,int bw,int bh,const int* qs) const {
    int patch[1024],co[1024];
    ac.guide.assign(bw*bh,0);
    for (int axis=0;axis<(lumaQ3 ? 1 : 2);++axis) {
      const int left=x-(axis ? bw : 0),top=y-(axis ? 0 : bh);
      if (!lumaQ3 && (left<0 || top<0)) continue;
      for (int j=0;j<bh;++j) for (int i=0;i<bw;++i)
        patch[j*bw+i]=(lumaQ3 ? (int((*lumaQ3)[size_t(y+j)*w+x+i])+4)>>3 : ref(left+i,top+j))-512;
      fwdTx(bw,bh,0,patch,co,qs);
      for (int k=1;k<bw*bh;++k) ac.guide[k]=max(ac.guide[k],abs(co[k]));
    }
  }

  int codeCoeffs(int bw,int bh,int g,int* co,const int* qs,const uint16_t* zz,bool dq=false,int x=-1,int y=-1,int w=0,int h=0,
                 const int* pred=nullptr,bool large=false) {
    // Cascade variants have independent EOB and sign traversals. Decode
    // the source levels first, then replay them without touching prediction
    // or the reconstruction. Both passes see the same top and left history.
    if (io.stepSyntax==3 && io.mirror && io.mirror->motif) {
      ck(!enc && !dq);
      AC* dest=io.mirror;
      io.mirror=nullptr;
      const int any=codeCoeffs(bw,bh,g,co,qs,zz,dq,x,y,w,h,pred,large);
      int levels[1024];
      for (int k=0;k<bw*bh;++k) {
        ck(qs[k]>0 && co[k]%qs[k]==0);
        levels[k]=co[k]/qs[k];
      }
      swap(io,*dest); enc=true;
      ck(any==codeCoeffs(bw,bh,g,levels,qs,zz,dq,x,y,w,h,pred,large));
      swap(io,*dest); enc=false;
      io.mirror=dest;
      return any;
    }
    if (max(bw,bh)>=8 && io.richMode==3) {
      ck(!dq && !io.mirror);
      return groupedCoeffs(io,bw,bh,g,co,qs);
    }
    if (max(bw,bh)>=8 && io.mirror && io.mirror->richMode==3) {
      ck(!dq && !enc);
      AC* mirror=io.mirror; io.mirror=nullptr;
      const int any=normalCoeffs(bw,bh,g,co,qs,zz,false);
      int levels[32*32];
      for (int i=0;i<bw*bh;++i) {
        ck(qs[i]>0 && co[i]%qs[i]==0);
        levels[i]=co[i]/qs[i];
      }
      ck(any==groupedCoeffs(*mirror,bw,bh,g,levels,qs));
      io.mirror=mirror;
      return any;
    }
    const bool spatial=io.spectral==3 || (io.mirror && io.mirror->spectral==3);
    AC* signCoder=io.projected ? &io : io.mirror;
    const bool boundary=signCoder && signCoder->boundary;
    if (spatial || boundary) startTxbContext(x,y,w?w:bw,h?h:bh);
    if (boundary) {
      const int cols=w?w:bw,rows=h?h:bh;
      I err=0;
      if (pred && x>0) for (int j=0;j<rows;++j) err+=abs(ref(x-1,y+j)-pred[j*cols]);
      if (pred && y>0) for (int i=0;i<cols;++i) err+=abs(ref(x+i,y-1)-pred[i]);
      const I area=I(q)*((x>0?rows:0)+(y>0?cols:0));
      const int gap=!pred ? 7 : int(err>0)+int(16*err>area)+int(8*err>area)+
          int(4*err>area)+int(2*err>area)+int(err>area);
      if (signCoder->motif) {
        signCoder->guided=pred && !large && !groupMacro && x>=0 && y>=0 && x+bw<=this->w && y+bh<=this->h;
        if (signCoder->guided) motifSpectrum(*signCoder,x,y,bw,bh,qs);
        signCoder->extent=-1;
        if (signCoder->sparse && signCoder->guided && lumaQ3) {
          const auto& plane=chromaUQ3?*chromaUQ3:*lumaQ3;
          int samples[1024],step[1024];
          for (int j=0;j<bh;++j) for (int i=0;i<bw;++i) {
            const int k=(y+j)*this->w+x+i,l=j*bw+i;
            samples[l]=((int(plane[k])+4)>>3)-512;
            step[l]=max(1,qs[l]/8);
          }
          signCoder->aux.resize(bw*bh);
          fwdTx(bw,bh,0,samples,signCoder->aux.data(),step);
          int peak=0;
          for (int k=1;k<bw*bh;++k) if (abs(signCoder->aux[zz[k]])>3) peak=k;
          int exp=0;
          while (peak>0) {++exp;peak>>=1;}
          signCoder->extent=exp;
          signCoder->depth=0;
        }
      }
      signCoder->edgeClass=gap+8*(txbActivity+4*int(groupMacro));
    }
    const int entryBin=int(io.tape.size());
    const bool deferred=!enc && io.swift.signs && voteEligible(bw,bh,pred,large);
    io.swift.defer=deferred;
    const int any=normalCoeffs(bw,bh,g,co,qs,zz,dq);
    if(deferred){
      io.swift.reading=true;
      if(any) readSwift(bw,bh,co,zz,x,y,pred);
      io.swift.reading=false;
      io.swift.defer=false;
    }
    if (any && collectVotes && voteEligible(bw,bh,pred,large))
      collectBlock(bw,bh,co,x,y,pred,entryBin);
    if (any && signCoder && signCoder->projected) {
      ck(!dq && (flags & F_REVERSE_COEFF));
      projectSigns(*signCoder,bw,bh,co,qs,zz,x,y,pred,large);
    }
    if (spatial || boundary) {
      int n=0;
      for (int i=0;i<bw*bh;++i) n+=co[i]!=0;
      const int activity=n==0?0:n<=max(bw,bh)/2?1:n<=max(bw,bh)?2:3;
      saveTxbContext(x,y,w?w:bw,h?h:bh,co[0],activity);
    }
    return any;
  }
  bool fastLast=false;
  static int lastNonzero(const int* co,const uint16_t* zz,int w,int h){
    const int count=w*h;
    // The standard P2 matrices have a 16-coefficient aligned length.
    // Preserve the exact scan, including all rectangular shapes.
    if(count>=64 && zz==scanOf(w,h)){
      static const auto lut=[]{
        array<array<int,1024>,16> inv{};
        for(int i=0;i<4;++i)for(int j=0;j<4;++j)if(abs(i-j)<=1){
          int w=4<<i,h=4<<j;const auto* path=scanOf(w,h);
          for(int k=0;k<w*h;++k)inv[i*4+j][path[k]]=k+1;
        }
        return inv;
      }();
      auto ix=lut[4*sizeCls(w)+sizeCls(h)].data();
      auto m=_mm256_setzero_si256();
      for(int k=0;k<count;k+=8){
        auto z=_mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(co+k)),_mm256_setzero_si256());
        auto a=_mm256_loadu_si256((const __m256i*)(ix+k));
        m=_mm256_max_epi32(m,_mm256_andnot_si256(z,a));
      }
      auto q=_mm_max_epi32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));
      q=_mm_max_epi32(q,_mm_srli_si128(q,8));
      q=_mm_max_epi32(q,_mm_srli_si128(q,4));
      return _mm_cvtsi128_si32(q)-1;
    }
    int k=count-1;while(k>=0&&!co[zz[k]])--k;return k;
  }
  int normalCoeffs(int bw,int bh,int g,int* co,const int* qs,const uint16_t* zz,bool dq) {
    const int s = sizeCls(max(bw, bh)), count = bw * bh;
    int last = -1;
    if(enc && fastLast) last=lastNonzero(co,zz,bw,bh);
    else if (enc) for (int k = count - 1; k >= 0; --k) if (co[zz[k]]) { last = k; break; }
    io.bucket = B_CBP;
    const bool spatial=io.spectral==3 || (io.mirror && io.mirror->spectral==3);
    const int c=cxCbp(g,s);
    int any;
    if (io.boundary) any=io.endBit(c,last>=0);
    else if (io.mirror && io.mirror->boundary) {
      any=io.bitCore(c,last>=0);
      io.mirror->bucket=B_CBP; io.mirror->endBit(c,any);
    } else any=spatial ? io.richBit(c,last>=0,1+txbActivity+4*int(groupMacro)+8*txbHave)
                       : io.bit(c,last>=0);
    if (!enc) fill_n(co, count, 0);
    if (any && (flags & F_REVERSE_COEFF)) {
      if(fastIntra && !io.mirror && !io.richMode && !io.projected && !io.boundary && io.stepSyntax!=3 && !dq)
        codeReverseCoeff<true>(bw, bh, s, g, zz, last, co, qs,false);
      else codeReverseCoeff<false>(bw, bh, s, g, zz, last, co, qs,dq);
    } else if (any) {
      // Legacy square syntax retains forward traversal, including the last significance.
      io.bucket = B_EOB;
      last = truncCode(cxEob(s, 0), count, last);
      ck(last >= 0 && last < count);
      for (int k = 0; k <= last; k++) {
        int idx = zz[k], band = min(5, (k * 6) / count);
        int v = co[idx], a = abs(v);
        io.bucket = B_SIG;
        if (!io.bit(cxSig(g, s, band), a != 0)) continue;
        int m = codeMagnitude(a, band);
        io.bucket = B_SIGN;
        int sign = io.bit(cxSign(idx), v < 0);
        co[idx] = signedLevel(m, sign, qs[idx]);
      }
    }
    return any;
  }

  // Encoder-only local search. Every proposal gets the same initial coder
  // state, the final quant matrix, correct inverse transform and clipping.
  // Keep the work bounded, including for large transforms/high bit depths.
  int quantSearch = 0;
#include "picture.inc"
#include "greedy_quant.inc"

  void pixelQuant(int x, int y, int bw, int bh, int type, int g,
                  const int* pr, int* co, const int* qs, const I* unrounded, const uint16_t* zz,
                  const int* residualMap) {
    if (fastIntra && bw<=8 && bank) return;
    if (activity.cells && !residualSearch && quantSearch == 1) {
      if (std::all_of(co,co+bw*bh,[](int v) { return v==0; })) return;
      const auto s = activity.block(x,y,bw,bh);
      if (s.noise >= std::max(4,q/3) && s.line*4 < s.noise) { ++noiseTrials; return; }
    }
    const bool largeClosure=(greedyQuant&1) && type==0 && max(bw,bh)>=16;
    if (quantSearch == 2 && !largeClosure) {
      if (max(bw, bh) <= 8 && residualSearch && type == 0) {
        int proposal[64];
        if (trellisProposal<false>(bw, bh, g, qs, unrounded, zz, proposal))
          std::copy_n(proposal, bw * bh, co);
      }
      return;
    }
    int proposal[32 * 32];
    // With search 2 the reverse candidate is the only alternative. Avoid a
    // checkpoint, trial entropy and inverse transform when it is unchanged.
    if (quantSearch==2 && !reverseProposal(bw,bh,g,qs,unrounded,zz,co,proposal)) return;
    auto& base = quantTrial;
    base.save(io);
    const double prior = io.rdBits();
    const int count = bw * bh;
    const int cw = max(0, min(bw, w - x)), ch = max(0, min(bh, h - y));
    double best = HUGE_VAL;
    int temp[32 * 32], out[32 * 32];
    auto test = [&](const int* v) {
      if (best != HUGE_VAL && std::equal(v, v + count, co)) return;
      std::copy_n(v, count, temp);
      codeCoeffs(bw, bh, g, temp, qs, zz);
      const double bits = io.rdBits() - prior;
      base.restore(io);
      if (rdObjective(0, bits) >= best) return;
      invTx(bw, bh, type, temp, out);
      I se = 0;
      if (edgeRd || msRd || gridRd) se=multiLoss(x,y,cw,ch,[&](int i,int j) {
        const int k=j*bw+i;
        return I(clampi(pr[k]+out[residualMap?residualMap[k]:k],0,mx)-src[size_t(y+j)*W+x+i]);
      });
      else if (d == 10 && cw == bw && ch == bh && !residualMap)
        se = residualSse10(bw, bh, W, mx, src.data() + size_t(y) * W + x, pr, out);
      else for (int j = 0; j < ch; ++j)
        for (int i = 0; i < cw; ++i) {
          const int k = j * bw + i;
          const I diff = clampi(pr[k] + out[residualMap ? residualMap[k] : k], 0, mx) - src[size_t(y + j) * W + x + i];
          se += diff * diff;
        }
      const double cost = rdObjective(se, bits);
      if (cost < best) {
        best = cost;
        if (v != co) std::copy_n(v, count, co);
      }
    };
    test(co);       // nearest scalar rounding, not the legacy RDOQ proxy
    if (quantSearch==2) { test(proposal); return; }
    if (largeClosure && reverseProposal(bw,bh,g,qs,unrounded,zz,co,proposal)) test(proposal);
    fill_n(proposal,count,0);
    test(proposal); // whole-block skip
    if (quantSearch == 1) {
      if (residualSearch && type == 0 && max(bw, bh) <= 8 &&
          trellisProposal<false>(bw, bh, g, qs, unrounded, zz, proposal)) test(proposal);
      else {
        for (int k = 0; k < count; ++k) {
          const I step = I(IPC1_NORM) * qs[k];
          const I a = unrounded[k];
          const int lev = int((abs(a) + step / 4) / step);
          proposal[k] = a < 0 ? -lev : lev;
        }
        test(proposal);
      }
      return;
    }
    for (int bias : {1, 0}) {  // 1/4 or zero rounding bias, vs. scalar 1/2
      for (int k = 0; k < count; ++k) {
        const I step = I(IPC1_NORM) * qs[k];
        const I a = unrounded[k];
        const int lev = int((abs(a) + bias * (step / 4)) / step);
        proposal[k] = a < 0 ? -lev : lev;
      }
      test(proposal);
    }
    // Sweep a few residual tail coefficients as individual proposals. Each
    // next test starts from the accepted vector, not from a losing proposal.
    auto tryLevel = [&](int idx, int lev) {
      if (lev == co[idx] || abs(lev) >= (1 << 22) || I(abs(lev)) * qs[idx] >= (1 << 23)) return;
      std::copy_n(co, count, proposal);
      proposal[idx] = lev;
      test(proposal);
    };
    const int n = max(bw, bh);
    int budget = n <= 8 ? 8 : n <= 16 ? 6 : 4;
    for (int k = count - 1; k >= 4 && budget > 0; --k) {
      const int idx = zz[k], lev = co[idx];
      if (!lev) continue;
      --budget;
      tryLevel(idx, lev > 0 ? lev - 1 : lev + 1);
      if (abs(lev) > 1) tryLevel(idx, 0);
    }
    for (int k = 3; k >= 0; --k) {
      const int idx = zz[k], lev = co[idx];
      if (lev != 0) tryLevel(idx, lev > 0 ? lev - 1 : lev + 1);
      // Moving away from zero can reduce rounded pixel SSE. Do not add a
      // coefficient of either sign at a position whose exact transform is zero.
      if (unrounded[idx]) tryLevel(idx, lev + (unrounded[idx] < 0 ? -1 : 1));
    }
    if (residualSearch && type == 0 && n <= 8 && trellisProposal<false>(bw,bh,g,qs,unrounded,zz,proposal))
      test(proposal);
  }

  void storeLeaf(int x,int y,int bw,int bh,const int* pr,const int* out,const int* map) {
    const auto upper=_mm256_set1_epi32(mx);
    for (int j=0;j<bh;++j) {
      int* dst=rec.data()+size_t(y+j)*W+x;
      int i=0;
      if (!map) for (;i+8<=bw;i+=8) {
        auto v=_mm256_loadu_si256((const __m256i*)(pr+j*bw+i));
        if (out) v=_mm256_add_epi32(v,_mm256_loadu_si256((const __m256i*)(out+j*bw+i)));
        v=_mm256_min_epi32(upper,_mm256_max_epi32(v,_mm256_setzero_si256()));
        _mm256_storeu_si256((__m256i*)(dst+i),v);
      }
      for (;i<bw;++i) {
        const int k=j*bw+i;
        dst[i]=clampi(pr[k]+(out ? out[map ? map[k] : k] : 0),0,mx);
      }
    }
  }

  // Only the residual is optionally permuted. src/pr stay in picture order.
  int codeLeafCore(int x, int y, int bw, int bh, int type, const int* pr, const int* residualMap, bool dq, int st=0, bool stEligible=false) {
    int co[32 * 32];
    const int* qs = cachedSteps(bw,bh,type);
    const int g = nbrCtx(x, y);
    const uint16_t* zz = scanOf(bw, bh);
    if (enc) {
      I unrounded[32 * 32];
      I* target = pixelRdoq || dq || st ? unrounded : nullptr;
      if (!cachedSourceDct(x, y, bw, bh, type, pr, residualMap, qs, co, target)) {
        int res[32 * 32];
        for (int j = 0; j < bh; ++j)
          for (int i = 0; i < bw; ++i) {
            const int k = j * bw + i;
            res[residualMap ? residualMap[k] : k] = src[size_t(y + j) * W + x + i] - pr[k];
          }
        fwdTx(bw, bh, type, res, co, qs, target);
      }
      if (st) {
        secondaryFwd(bw,st,zz,qs,unrounded,co);
        if (bw<=8) {
          int z[64];
          if (trellisProposal<false>(bw,bh,g,qs,unrounded,zz,z)) copy_n(z,bw*bh,co);
        }
      } else if (dq) searchDependent(x,y,bw,bh,g,pr,co,qs,unrounded,zz,residualMap);
      else if (pixelRdoq) pixelQuant(x, y, bw, bh, type, g, pr, co, qs, unrounded, zz, residualMap);
      else if (bw == bh) rdoq(bw, co, qs);
      if (!st && !dq && (preset==1 || preset==2) && residualSearch && type==0) {
        for (int v=0; v<bh; ++v) for (int u=0; u<bw; ++u) {
          const int i=v*bw+u;
          if (abs(co[i])==1 && 4*(u*bh+v*bw)>=bw*bh &&
              I(100)*abs(unrounded[i]) < I(deadZone)*IPC1_NORM*qs[i]) co[i]=0;
        }
      }
    }
    const int any = [&] {
      const int visible = io.ntTrace ? max(0, min(bw, w - x)) * max(0, min(bh, h - y)) : 0;
      NtCoeffScope scope(io.ntTrace, bw, bh, type, visible);
      const int result = codeCoeffs(bw, bh, g, co, qs, zz,dq,x,y,0,0,type || residualMap ? nullptr : pr);
      scope.nonempty(result);
      return result;
    }();
    if (rectDiag) for (int k = 0; k < bw * bh; ++k) codedNz += co[k] != 0;
    nz[mapIdx(W, x, y)] = uint8_t(any);
    if (committed && !stEligible) {
      replayBlock(x,y,bw,bh);
      return any;
    }
    if (!any) {
      storeLeaf(x,y,bw,bh,pr,nullptr,nullptr);
      return 0;
    }
    if (stEligible) {
      io.bucket=B_TX;
      const int cx=CX_R_STX+3*sizeCls(bw)+int(g!=0);
      if (ntTagged(io.ntTrace,ntSecondarySelect,[&]{return io.bit(cx,st!=0);}))
        st=1+ntTagged(io.ntTrace,ntSecondaryKind,[&]{return io.bit(CX_R_STX+12+sizeCls(bw),st==2);});
      else st=0;
    }
    if (st) secondaryInv(bw,st,zz,co);
    int out[32 * 32];
    invTx(bw, bh, type, co, out);
    storeLeaf(x,y,bw,bh,pr,out,residualMap);
    return any;
  }
  void codeLeaf(int x, int y, int n, int type, const int* pr) { codeLeaf(x, y, n, n, type, pr); }

  // Is MI=LINE usable at (x,y)?  Only inside a stripe whose shared line is on AND
  // whose two fitted levels actually differ.
  bool lineUsable(int x) const {
    if (!(flags & 16)) return false;
    const Fit& t = line[x / 64];
    return t.on && t.L != t.R;
  }

  // Previously decoded leaf mode, per 4x4 cell, for the neighbour-mode predictor.
  // Only modes whose prediction depends solely on causal reconstructed neighbours
  // are eligible to be inherited (all of V/H/SMOOTH*/PAETH/directional/DC do, so
  // the whole set qualifies).  DC itself is cheap already, so we exclude it.
  // Committed 4x4 leaf modes for the AV2 EEF neighbour smoothness test, and the
  // committed prediction mode map.  For profile 6 the mode map keeps the old
  // (implicit-mode) placeholder so no other syntax or derivation changes.
  vector<uint8_t> modeMap, lfEdges, eefMode;
  static inline int mapIdx(int W, int x, int y) { return (y / 4) * (W / 4 + 1) + x / 4; }
  int nbrMode(int x, int y) const {
    int a = -1, b = -1;
    if (x >= 4) { int v = modeMap[mapIdx(W, x - 4, y)]; if (v != 0xFF) a = v; }
    if (y >= 4) { int v = modeMap[mapIdx(W, x, y - 4)]; if (v != 0xFF) b = v; }
    if (a < 0) return b;
    if (b < 0) return a;
    return a == b ? a : -1;                    // ambiguous -> no inheritance
  }

  // Number of modes actually available for a given flag combination.
  int modeCount() const {
    if (!(flags & 1)) return 1;
    int base = (flags & 2) ? N_BASIC + N_DIR : N_BASIC;
    if (flags & 16) base += 1;          // M_LINE
    if (flags & 8) base += 1;           // M_BOUND
    return base;
  }
  // mode list is not contiguous when LINE/BOUND are enabled without direction,
  // so encode the mode id as an index into an explicit table.
  int modeList[16]{};
  int modeCountList = 0;
  void buildModeList() {
    modeCountList = 0;
    modeList[modeCountList++] = M_DC;
    if (!(flags & 1)) return;
    for (int k = M_V; k <= M_SMOOTH_H; k++) modeList[modeCountList++] = k;
    if (flags & 2) for (int k = FIRST_DIR; k < FIRST_DIR + N_DIR; k++) modeList[modeCountList++] = k;
    if (flags & 16) modeList[modeCountList++] = M_LINE;
    if (flags & 8) modeList[modeCountList++] = M_BOUND;
    if (flags & 128) modeList[modeCountList++] = M_PLANAR;
  }
  int modeToIdx(int m) const {
    for (int i = 0; i < modeCountList; i++) if (modeList[i] == m) return i;
    return 0;
  }
  int idxToMode(int i) const { return (i >= 0 && i < modeCountList) ? modeList[i] : M_DC; }

  // Truncated binary code (canonical form): codes values 0..n-1 with no wasted
  // bit patterns, so the decoder can never produce an out-of-range value.
  //
  //   bits   = ceil(log2(n)),  cutoff = (1 << bits) - n
  //   value < cutoff   -> bits-1 bit code, value as-is
  //   value >= cutoff  -> bits-1 bit high part = (v+cutoff)>>1, then low bit
  //
  // The two io.fixed calls must use DISJOINT context ranges: the first uses
  // cx .. cx+bits-2 (bits-1 contexts) and the second uses cx+bits-1 (one context).
  int truncCode(int cx, int n, int v = 0) {
    ck(n >= 1);
    if (n == 1) return 0;
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    int cutoff = (1 << bits) - n;
    if (cutoff == 0) {                            // power of two: plain fixed length
      int x = io.fixed(cx, bits, enc ? v : 0);
      ck(x < n);
      return x;
    }
    if (enc) {
      if (v < cutoff) return io.fixed(cx, bits - 1, v);
      int code = v + cutoff;
      int hi = code >> 1, lo = code & 1;
      int x = io.fixed(cx, bits - 1, hi);
      ck(x >= cutoff);
      io.fixed(cx + bits - 1, 1, lo);
      return v;
    }
    int x = io.fixed(cx, bits - 1, 0);
    if (x < cutoff) return x;
    int lo = io.fixed(cx + bits - 1, 1, 0);
    int r = (x << 1) - cutoff + lo;
    ck(r < n);
    return r;
  }

  // Cheap-prediction path: when flags bit 256 is set the encoder does NOT signal a
  // per-block mode at all.  It uses the causally-derived mode instead, so a smooth
  // region pays zero mode bits.  This directly attacks the measured overhead of
  // ~8 B/leaf at very low bit-rates (see docs/GAP.zh.md).
  int derivedMode(int x, int y, int n) const {
    int nb = nbrMode(x, y);
    if (nb >= 0) return nb;
    // no decoded neighbour mode: pick by one cheap gradient test
    int gh = 0, gv = 0;
    if (y > 0)
      for (int i = 0; i < n; i += 2) gh += abs(anchor(x + i + 1, y - 1) - anchor(x + i, y - 1));
    if (x > 0)
      for (int j = 0; j < n; j += 2) gv += abs(anchor(x - 1, y + j + 1) - anchor(x - 1, y + j));
    return gh >= gv ? M_H : M_V;
  }

  struct TemplateDir { int offset, inv; bool left; };
  static constexpr TemplateDir templateDirs[] = {
    {0,0,false}, {0,0,true}, {8,0,false}, {16,0,false}, {8,0,true}, {16,0,true},
    {-4,64,false}, {-8,32,false}, {-16,16,false}, {-32,8,false}, {-64,4,false},
  };
  struct TemplateEdges {
    // Index 0 is the shared corner, then indices 1..width/height.
    int top[34], left[34];
  };
  TemplateEdges templateEdges(int x, int y, int bw, int bh) const {
    TemplateEdges e{};
    for (int i = -1; i < bw; ++i) e.top[i + 1] = ref(x + i, y - 1);
    for (int j = -1; j < bh; ++j) e.left[j + 1] = ref(x - 1, y + j);
    return e;
  }
  static int templateInterp(const int* p, int len, int z) {
    const int k = clampi(z + 16, 0, 16 * len);
    const int a = k / 16, frac = k % 16;
    return ((16 - frac) * p[a] + frac * p[min(a + 1, len)] + 8) / 16;
  }
  static int templatePixel(const TemplateEdges& e, const TemplateDir& dir,
                           int bw, int bh, int i, int j) {
    if (dir.left) return templateInterp(e.left, bh, 16 * j + (i + 1) * dir.offset);
    const int z = 16 * i + (j + 1) * dir.offset;
    if (z >= -16) return templateInterp(e.top, bw, z);
    return templateInterp(e.left, bh, 16 * j - (i + 1) * dir.inv);
  }
  int templateCandidate(int x, int y, int bw, int bh) const {
    if (x < 2 || y < 2) return -1;
    // Fit to the reconstructed L immediately outside the leaf, using the
    // NEXT outer L. Limit all projections to that edge and its corner.
    const auto inner = templateEdges(x, y, bw, bh);
    const auto outer = templateEdges(x - 1, y - 1, bw + 1, bh + 1);
    const int n = bw + bh;
    int sum = 0;
    for (int i = 1; i <= bw; ++i) sum += outer.top[i + 1];
    for (int j = 1; j <= bh; ++j) sum += outer.left[j + 1];
    const int dc = (sum + n / 2) / n;
    int dcErr = 0;
    for (int i = 1; i <= bw; ++i) dcErr += abs(inner.top[i] - dc);
    for (int j = 1; j <= bh; ++j) dcErr += abs(inner.left[j] - dc);
    const int minGain2 = n * (1 << (d - 8));
    if (2 * dcErr < minGain2) return -1;
    int best = dcErr, chosen = -1;
    for (int k = 0; k < int(sizeof(templateDirs) / sizeof(templateDirs[0])); ++k) {
      int err = 0;
      for (int i = 1; i <= bw; ++i)
        err += abs(inner.top[i] - templatePixel(outer, templateDirs[k], bw + 1, bh + 1, i, 0));
      if (err >= best) continue;
      for (int j = 1; j <= bh; ++j)
        err += abs(inner.left[j] - templatePixel(outer, templateDirs[k], bw + 1, bh + 1, 0, j));
      if (err < best) { best = err; chosen = k; }
    }
    return 8 * best < 7 * dcErr && 2 * (dcErr - best) >= minGain2 ? chosen : -1;
  }

  int codeTx(int n, int g, int type) {
    if (!txValid(n, 1)) return 0;
    NtPhaseScope ntTxTypeScope(io.ntTrace, ntTxType);
    io.bucket = B_TX;
    const int cx = cxTx(g, sizeCls(n));
    const int one = io.bit(cx, type != 0);
    return one ? 1 + (txValid(n, 2) ? io.bit(cx + 1, type == 2) : 0) : 0;
  }
  void leafHistory(int x, int y, int bw, int bh, int mode, uint8_t railWord = 0, const StepState* step = nullptr) {
    ++hits[mode];
    // Preserve the DC placeholder for implicit syntax (and rectangles).
    const uint8_t k = uint8_t((flags & 256) ? M_DC : mode);
    for (int j = 0; j < bh; j += 4)
      for (int i = 0; i < bw; i += 4) {
        const int idx = mapIdx(W, x + i, y + j);
        modeMap[idx] = k;
        if (!eefMode.empty()) eefMode[idx] = uint8_t(mode);
        if (!lfEdges.empty()) lfEdges[idx]=uint8_t((lfEdges[idx]&12) | (i==0) | ((j==0)<<1));
        if (!railModeMap.empty()) railModeMap[idx] = railWord;
        if (!stepModeMap.empty()) stepModeMap[idx] = step ? *step : StepState{};
      }
  }

  void templateLeaf(int x, int y, int bw, int bh, int dc, int fallback) {
    const bool rect = bw != bh;
    const int s = sizeCls(max(bw, bh));
    const int slot = rect ? 2 : 0;
    const int k = templateCandidate(x, y, bw, bh);
    const bool eligible = k >= 0;
    const bool select = eligible && (flags & F_TEMPLATE_SELECT);
    auto emit = [&](bool want, int& type) {
      bool use = eligible;
      if (select) {
        io.bucket = B_MODE;
        const double before = rectDiag ? io.cost[B_MODE] : 0.0;
        use = ntTagged(io.ntTrace, ntTemplateUse, [&] { return io.bit(CX_TEMPLATE + s + 4 * rect, want); }) != 0;
        if (rectDiag) templateBits += io.cost[B_MODE] - before;
      }
      NtFamilyScope ntMode(io.ntTrace, use ? ntTemplate : ntBase);
      type = rect ? 0 : codeTx(bw, nbrCtx(x, y), type);
      int pr[32 * 32];
      if (use) {
        const auto e = templateEdges(x, y, bw, bh);
        const auto& dir = templateDirs[k];
        for (int j = 0; j < bh; ++j)
          for (int i = 0; i < bw; ++i) pr[j * bw + i] = templatePixel(e, dir, bw, bh, i, j);
      } else if (fallback == M_DC) fill_n(pr, bw * bh, dc);
      else {
        for (int j = 0; j < bh; ++j)
          for (int i = 0; i < bw; ++i) pr[j * bw + i] = pred(fallback, x, y, bw, i, j, dc, 0, 0, 0);
      }
      codeLeaf(x, y, bw, bh, type, pr);
      return use;
    };
    const bool rdo = enc && (rd || partRd || pixelRdoq);
    const int modes = 1 + (rdo && select && proposeTemplate);
    const int types = (rdo && searchTx && !rect && txValid(bw, 1)) ? 3 : 1;
    int type = 0;
    bool use;
    if (types == 1 && modes == 1) use = emit(false, type);
    else {
      // Test each prediction/TX pair from the same coder and causal pixels.
      // In a tie, DCT wins first; within one type the old predictor wins.
      auto& entry = templateTrials.entry;
    auto& winner = templateTrials.winner;
      entry.p = winner.p = this;
      entry.snapshot(x, y, bw, false, SIZE_MAX, bh);
      const double prior = io.rdBits();
      double best = HUGE_VAL;
      use = false;
      for (int t = 0; t < types; ++t) for (int m = 0; m < modes; ++m) {
        if (m || t) entry.restore(x, y, bw);
        int written = t;
        const bool predicted = emit(m != 0, written);
        const double score = rdObjective(blockSse(x, y, bw, bh), io.rdBits() - prior);
        if (score < best) {
          best = score;
          type = written;
          use = predicted;
          winner.snapshot(x, y, bw, false, entry.state.pos / 8, bh);
        }
      }
      winner.restore(x, y, bw);
    }
    if (txDiag && !rect && s <= 1) ++txCounts[3 * s + type];
    templateCounts[slot] += eligible;
    templateCounts[slot + 1] += use;
    leafHistory(x, y, bw, bh, fallback);
  }

#include "adaptive.inc"
#include "rail.inc"

  struct RailTuple { RailPick pick; bool shear; };
  static int wordForRail(RailTuple t) {
    int rank = 0;
    while (rank < 9 && railSlopes[rank] != t.pick.slope) ++rank;
    ck(rank < 9 && (t.pick.axis == 0 || t.pick.axis == 1));
    return 1 + 2 * (9 * t.pick.axis + rank) + int(t.shear);
  }
  static RailTuple railForWord(int w) {
    ck(w > 0 && w <= 36);
    const int idx = (w - 1) / 2;
    return {{idx / 9, railSlopes[idx % 9]}, ((w - 1) & 1) != 0};
  }
  struct RailNeighbor { int n = 0, word = 0, state = 0; };
  RailNeighbor railNeighbor(int x, int y, int mask) const {
    if (railModeMap.empty()) return {};
    int top = railModeMap[mapIdx(W, x, y - 4)], left = railModeMap[mapIdx(W, x - 4, y)];
    if (top && (top>36 || !(mask & (1 << railForWord(top).pick.axis)))) top = 0;
    if (left && (left>36 || !(mask & (1 << railForWord(left).pick.axis)))) left = 0;
    return {int(top != 0) + int(left != 0), top ? top : left,
            top && left ? (top == left ? 2 : 1) : 0};
  }
  static int cxRailOn(int tools, int cls, RailNeighbor n) {
    return (tools & T_RAIL_MODEL) ? CX_RAIL_NEIGHBOR + 3 * cls + n.n : CX_RAIL_ON + cls;
  }
  static RailTuple railParameters(AC& ac, int tools, int nAxes, int s,
                                  RailNeighbor n, RailTuple opt) {
    NtPhaseScope ntRailScope(ac.ntTrace, ntRailParams);
    const bool mayRepeat = (tools & T_RAIL_MODEL) && n.word;
    if (mayRepeat && ntTagged(ac.ntTrace, ntRailRepeat, [&] {
          return ac.bit(CX_RAIL_REPEAT + n.state, ac.enc && wordForRail(opt) == n.word);
        }))
      return railForWord(n.word);
    static constexpr int mags[] = {0, 3, 6, 10, 16};
    const int axis = nAxes == 3 ? ac.bit(CX_RAIL_AXIS, opt.pick.axis) : int(nAxes == 2);
    int mag = 0;
    while (mag < 4 && ac.bit(CX_RAIL_SLOPE + mag, abs(opt.pick.slope) > mags[mag])) ++mag;
    const int slope = mag && ac.bit(CX_RAIL_SIGN, opt.pick.slope < 0) ? -mags[mag] : mags[mag];
    const bool shear = (tools & T_SHEAR) && slope && ntTagged(ac.ntTrace, ntRailShear, [&] {
      return ac.bit(CX_RAIL_SHEAR + s, opt.shear);
    });
    const RailTuple result{{axis, slope}, shear};
    ck(!mayRepeat || wordForRail(result) != n.word);  // no noncanonical explicit copy
    return result;
  }

  // AV2 EEF over the rail predictor's reference edges (the immediate above / left
  // line and their committed extension).  railSlopes are cotangents in Q3:
  // |slope| = 8*tan(angle from the edge normal), so 3/6/10/16 give 21/37/51/63
  // degrees, which is the degree delta the AV2 strength table expects.
  static int eefRailDeg(int slope) {
    switch (abs(slope)) {
      case 0: return 0;
      case 3: return 21;
      case 6: return 37;
      case 10: return 51;
      case 16: return 63;
      default: return 45;
    }
  }
  static void eefRailCopy(const int* src, int end, int strength, int corner, int* dst) {
    dst[0] = corner;
    const auto at = [&](int t) {
      if (t <= 0) return corner;
      if (t > end) t = end;
      return src[t];
    };
    if (!strength) {
      for (int i = 1; i <= end; ++i) dst[i] = src[i];
      return;
    }
    for (int i = 1; i <= end; ++i) {
      int s;
      if (strength == 1) s = 4 * at(i - 1) + 8 * at(i) + 4 * at(i + 1);
      else if (strength == 2) s = 5 * at(i - 1) + 6 * at(i) + 5 * at(i + 1);
      else s = 2 * at(i - 2) + 4 * at(i - 1) + 4 * at(i) + 4 * at(i + 1) + 2 * at(i + 2);
      dst[i] = (s + 8) >> 4;
    }
  }
  // Mirror of railPredict() (src/rail.inc) reading the EEF-filtered copies.
  void railPredictEef(const RailEdges& e, int bw, int bh, int axis, int slope, int* pr, const int* edgeA,
                      const int* edgeB) const {
    const int len = axis ? bh : bw, other = axis ? bw : bh;
    const bool cross = (railTools & T_CROSS) && slope > 0;
    for (int j = 0; j < bh; ++j)
      for (int i = 0; i < bw; ++i) {
        const int u = axis ? j : i, v = axis ? i : j;
        const int z = 8 * u - slope * (v + 1);
        const int* edge = axis ? edgeB : edgeA;
        const int* opp  = axis ? edgeA : edgeB;
        if (cross && z < -8) pr[j * bw + i] = railInterp(opp, other, 8 * v - rnd(64 * (u + 1), slope));
        else pr[j * bw + i] = railInterp(edge, slope < 0 ? e.end[axis] : len, z);
      }
  }

  void railLeaf(int x, int y, int bw, int bh, int dc, int fallback) {
    const RailEdges e = railEdges(x, y, bw, bh);
    if (!e.mask) {
      templateLeaf(x, y, bw, bh, dc, fallback);
      return;
    }
    const int s = sizeCls(max(bw, bh)) - 1, slot = bw == bh ? 0 : 3;
    const auto n = railNeighbor(x, y, e.mask);
    const int cx = cxRailOn(railTools, slot + s, n);
    const int mirrorCx = railMirrorTools ? cxRailOn(railMirrorTools, slot + s, n) : -1;
    auto emit = [&](bool want, RailPick pick, bool align, int type) {
      io.bucket = B_MODE;
      const double prior = rectDiag ? io.cost[B_MODE] : 0.0;
      const bool use = ntTagged(io.ntTrace, ntRailUse, [&] { return io.bit(cx, want, mirrorCx); }) != 0;
      if (rectDiag) railControlBits += io.cost[B_MODE] - prior;
      ++railCounts[slot];
      if (!use) {
        templateLeaf(x, y, bw, bh, dc, fallback);
        return;
      }
      const double before = rectDiag ? io.cost[B_MODE] : 0.0;
      // A model-only transcode mirrors the decisions instead of copying the
      // raw parameter bits: an explicit tuple may become a single repeat.
      AC* dest = railMirrorTools ? io.mirror : nullptr;
      if (dest) io.mirror = nullptr;
      const RailTuple t = railParameters(io, railTools, e.mask, s, n, {pick, align});
      if (dest) {
        io.mirror = dest;
        dest->bucket = B_MODE;
        (void)railParameters(*dest, railMirrorTools, e.mask, s, n, t);
      }
      const int axis = t.pick.axis, slope = t.pick.slope;
      const bool shear = t.shear;
      if (rectDiag) railParameterBits += io.cost[B_MODE] - before;
      ++railCounts[slot + 1];
      railCounts[slot + 2] += shear;
      ++railAxes[axis];
      int pr[32 * 32], map[32 * 32];
      if (qmProfile == 6) {
        int fa[100], fb[100];
        const int type = eefFiltType(x, y);
        const int strength = eefStrength(bw + bh, eefRailDeg(slope), type);
        const bool both = (railTools & T_CROSS) && slope > 0 && bw + bh >= 24 && e.end[0] && e.end[1];
        const int corner = both ? (5 * e.p[1][1] + 6 * e.p[0][0] + 5 * e.p[0][1] + 8) >> 4 : e.p[0][0];
        eefRailCopy(e.p[0], e.end[0], strength, corner, fa);
        eefRailCopy(e.p[1], e.end[1], strength, corner, fb);
        railPredictEef(e, bw, bh, axis, slope, pr, fa, fb);
      } else {
        railPredict(e, bw, bh, axis, slope, pr);
      }
      if (shear) railMap(bw, bh, axis, slope, map);
      NtFamilyScope ntMode(io.ntTrace, shear ? ntShear : ntRail);
      type = bw == bh ? codeTx(bw, nbrCtx(x, y), type) : 0;
      if (txDiag && bw == bh && bw == 8) ++txCounts[3 + type];
      codeLeaf(x, y, bw, bh, type, pr, shear ? map : nullptr,true);
      leafHistory(x, y, bw, bh, fallback, railModeMap.empty() ? 0 : uint8_t(wordForRail(t)));
    };
    if (!(enc && proposeRail && (rd || partRd || pixelRdoq)) || omitRail(x,y,bw,bh)) {
      emit(false, {}, false, 0);
      return;
    }
    // Compete against the complete old path, including its own template RD.
    // Candidate state and committed leaf counts belong to the same transaction.
    auto& entry = railTrials.entry;
    auto& winner = railTrials.winner;
    entry.p = winner.p = this;
    entry.snapshot(x, y, bw, true, SIZE_MAX, bh);
    const double prior = io.rdBits();
    emit(false, {}, false, 0);
    double best = rdObjective(blockSse(x, y, bw, bh), io.rdBits() - prior);
    if(fastIntra&&best<=double(bw*bh)*q*q/45)return;
    if(cheapTrial(x,y,bw,bh) && best<=double(bw*bh)*q*q/(candidate==2?22:10)){++routes[25];return;}
    winner.snapshot(x, y, bw, true, entry.state.pos / 8, bh);
    int railWin=0;
    auto test = [&](RailTuple t, int type) {
      entry.restore(x, y, bw);
      emit(true, t.pick, t.shear, type);
      const double score = rdObjective(blockSse(x, y, bw, bh), io.rdBits() - prior);
      if (score < best) {
        railWin=wordForRail(t);
        best = score;
        winner.snapshot(x, y, bw, true, entry.state.pos / 8, bh);
      }
      return score;
    };
    const bool allowShear = railTools & T_SHEAR;
    const bool tx = searchRailTx && bw == 8 && bh == 8;
    bool seen[37]{};          // exact tuple, with 0 reserved for no rail
    int seedWords[9], seedCount = 0; // four directions x two layouts, plus neighbour
    auto seed = [&](RailTuple t) {
      const int word = wordForRail(t);
      if (seen[word]) return;
      seen[word] = true;
      test(t, 0);
      if (tx) seedWords[seedCount++] = word;
    };
    const auto h=(route&129)&&bw==bh?hint(x,y,bw):nullptr;
    bool direct=h && h->cls>=2 && (!h->nearTie || h->cls==4);
    if(direct&&cautious&&(h->cls!=2||h->span<6*q))direct=false;
    const bool narrow=(candidate==3 || candidate==4 || candidate==9) && h && (candidate==4 || h->certain || (candidate==3 && !h->nearTie));
    if(narrow)direct=true;
    bool audit=direct && (route&128);
    const auto preferred=[&](){
      std::array<RailPick,4> a{{{-1,0},{-1,0},{-1,0},{-1,0}}};
      for(int id:{int(h->first),int(h->second)})if(e.mask&(1<<(id/9))){
        a[id/9]={id/9,pipe2::slope(id)};
        if(narrow || (h->cls==4&&!h->nearTie))break;
      }
      return a;
    };
    if(direct)++routes[5];
    else if(h)++routes[6];
    auto shortlist=direct&&(route&1)?preferred():railShortlist(x,y,bw,bh,e);
    for (const RailPick pick : shortlist) if (pick.axis >= 0) {
      seed({pick, false});
      if (allowShear && pick.slope && (!fastIntra || fullLines || !h || h->cls==3 || best>double(bw*bh)*q*q/10)) seed({pick, true});
      if (fastIntra && !fullLines && h && !h->nearTie)break;
    }
    if ((railTools & T_RAIL_MODEL) && n.word) seed(railForWord(n.word));

    if(audit&&railWin){
      bool retained=(railTools&T_RAIL_MODEL)&&railWin==n.word;
      for(auto pick:preferred())if(pick.axis>=0)
        retained|=wordForRail({pick,false})==railWin||(pick.slope&&wordForRail({pick,true})==railWin);
      ++routes[14];if(!retained)++routes[7];
    }

    // Enumerate untried orientations and layouts for the two smaller size
    // classes. For joint search, retain two extra DCT RD winners per axis.
    struct Ranked { double cost = HUGE_VAL; int word = 0; } ranked[2][2];
    if (wideRailSlope && std::max(bw, bh) <= 16) {
      for (int axis = 0; axis < 2; ++axis) if (e.mask & (1 << axis)) {
        auto& a = ranked[axis];
        for (int slope : railSlopes) for (int align = 0; align <= int(allowShear && slope); ++align) {
          const RailTuple t{{axis, slope}, align != 0};
          const int word = wordForRail(t);
          if (seen[word]) continue;
          seen[word] = true;
          const double score = test(t, 0);
          if (tx && score < a[1].cost) {
            if (score < a[0].cost) { a[1] = a[0]; a[0] = {score, word}; }
            else a[1] = {score, word};
          }
        }
      }
    }
    if (tx) {
      auto altTx = [&](int word) {
        if (!word) return;
        const RailTuple t = railForWord(word);
        test(t, 1);
        test(t, 2);
      };
      for (int i = 0; i < seedCount; ++i) altTx(seedWords[i]);
      for (const auto& a : ranked) for (const auto& r : a) altTx(r.word);
    }
    winner.restore(x, y, bw);
  }

#include "step.inc"

  void chromaLeafOld(int x, int y, int bw, int bh, int dc, int fallback) {
    if (railTools) {
      if ((railTools & T_STEP) && stepExtent(x, y, bw, bh)) stepLeaf(x, y, bw, bh, dc, fallback);
      else railLeaf(x, y, bw, bh, dc, fallback);
      return;
    }
    const int n = max(bw, bh);
    if (!(flags & F_ADAPT) || !adaptiveExtent(x, y, bw, bh)) {
      templateLeaf(x, y, bw, bh, dc, fallback);
      return;
    }
    const int slot = 2 * (bw != bh);
    const int cx = CX_ADAPT_ON + slot + sizeCls(n) - 1;
    auto costOfAdaptive = [&] { return io.cost[B_MODE] + io.cost[B_CBP] + io.cost[B_LEVEL] + io.cost[B_LOW]; };
    auto emit = [&](bool want, int axis, int type, int step) {
      io.bucket = B_MODE;
      const double prior = rectDiag ? io.cost[B_MODE] : 0.0;
      const bool use = io.bit(cx, want) != 0;
      if (rectDiag) adaptiveControlBits += io.cost[B_MODE] - prior;
      if (!use) {
        templateLeaf(x, y, bw, bh, dc, fallback);
        return -1;
      }
      const double before = rectDiag ? costOfAdaptive() : 0.0;
      const int written = adaptiveLeaf(x, y, bw, bh, axis, type, step);
      if (rectDiag) adaptivePayloadBits += costOfAdaptive() - before;
      leafHistory(x, y, bw, bh, fallback);
      return written;
    };
    int type;
    if (enc && proposeAdaptive && (rd || partRd || pixelRdoq)) {
      // Both branches can commit history/stats, so use a full leaf-region
      // transaction. Pixel residuals do not propagate any state past this leaf.
      Vegas entry, winner;
      entry.p = winner.p = this;
      entry.snapshot(x, y, bw, true, SIZE_MAX, bh);
      const double prior = io.rdBits();
      type = emit(false, 0, 0, 0);
      double best = rdObjective(blockSse(x, y, bw, bh), io.rdBits() - prior);
      winner.snapshot(x, y, bw, true, entry.state.pos / 8, bh);
      entry.restore(x, y, bw);
      const auto picks = adaptiveShortlist(x, y, bw, bh);
      for (int pick : picks) for (int step = 0; step < 3; ++step) {
        entry.restore(x, y, bw);
        const int selected = emit(true, pick % 2, pick / 2, step);
        const double score = rdObjective(blockSse(x, y, bw, bh), io.rdBits() - prior);
        if (score < best) {
          best = score;
          type = selected;
          winner.snapshot(x, y, bw, true, entry.state.pos / 8, bh);
        }
      }
      winner.restore(x, y, bw);
    } else type = emit(false, 0, 0, 0);
    ++adaptiveCounts[slot];
    if (type >= 0) {
      ++adaptiveCounts[slot + 1];
      ++adaptiveTypeCounts[type];
    }
  }

  void leaf(int x, int y, int n) {
    int dc = dcOf(x, y, n);
    if (flags & F_TEMPLATE) {
      chromaLeaf(x, y, n, n, dc, derivedMode(x, y, n));
      return;
    }
    int g = nbrCtx(x, y), s = sizeCls(n);
    int nmode = modeCountList;
    const bool local = localLine.on != 0;
    const bool explicitRd = rd && !(flags & 256);
    // Cache PLANAR only inside this invocation. Sibling/tree/stripe trials
    // can revisit the same (x,y,n) with a different causal boundary.
    Plane3 plane{0, 0, 0};
    bool havePlane = false;
    auto preparePlane = [&](int k) {
      if (k == M_PLANAR && !havePlane) {
        planarFit(x, y, n, plane.A, plane.Bx, plane.By);
        havePlane = true;
      }
    };
    int m = M_DC, gv = 0, type = 0, lvL = 0, lvR = 0;
    if (enc && !rd && !(flags & 256)) {
      I best = INT64_MAX;
      for (int idx = 0; idx < nmode; idx++) {
        int k = modeList[idx];
        if (k == M_LINE && !lineUsable(x)) continue;
        preparePlane(k);
        for (int t = 0; t < (k == M_BOUND ? 8 : 1); t++) {
          I cost = (k != M_DC ? 3 : 0) * I(q);
          for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++)
              cost += abs(src[size_t(y + j) * W + x + i] - pred(k, x, y, n, i, j, dc, t, 0, 0, plane));
          if (cost < best) { best = cost; m = k; gv = t; }
        }
      }
    }
    // ---- actual coding of (mode, geometry, tx) with RD shortlist
    auto emit = [&](int mm, int gg, int tx, int LL, int RR) {
      bool useLine = false;
      if (local) {
        ck(n <= 16);
        io.bucket = B_GEOM;
        useLine = io.bit(CX_LOCAL_USE + s * NGRP + g, mm == M_LINE) != 0;
      }
      if (useLine) mm = M_LINE;
      else if (flags & 256) {
        // implicit mode: both sides derive it from the causal neighbourhood, so no
        // mode symbol at all is written.
        mm = derivedMode(x, y, n);
      } else if (nmode > 1) {
        int mi = modeToIdx(mm);
        io.bucket = 4;
        mi = truncCode(cxMode(g, s), nmode, mi);
        mm = idxToMode(mi);
      } else mm = M_DC;
      if (!(flags & 256) && mm == M_BOUND) {
        // signal the boundary shape, then both fitted levels at full depth.  This
        // is expensive (3 + 2*d bits), so the encoder must only pick it when the
        // prediction gain genuinely pays; see the min-gain guard in leaf().
        io.bucket = B_GEOM;
        gg = io.fixed(cxGeom(5), 3, gg);
        LL = io.fixed(cxGeom(6), d, LL);
        RR = io.fixed(cxGeom(7), d, RR);
      }
      tx = codeTx(n, g, tx);
      ck(txValid(n, tx));
      preparePlane(mm);
      int pr[32 * 32];
      for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) pr[j * n + i] = pred(mm, x, y, n, i, j, dc, gg, LL, RR, plane);
      codeLeaf(x, y, n, tx, pr);
      return mm;
    };

    if (enc && (explicitRd || local)) {
      // Compare the legacy candidate set, plus local LINE when available,
      // from exactly the same arithmetic state.
      struct M { I sad; int k, g, L, R; };
      vector<M> ms;
      if (explicitRd) for (int idx = 0; idx < nmode; idx++) {
        int k = modeList[idx];
        if (k == M_LINE && !lineUsable(x)) continue;
        preparePlane(k);
        for (int t = 0; t < (k == M_BOUND ? 8 : 1); t++) {
          int LL = 0, RR = 0;
          if (k == M_BOUND) boundLevels(x, y, n, t, LL, RR);
          I sad = 0;
          for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++)
              sad += abs(src[size_t(y + j) * W + x + i] - pred(k, x, y, n, i, j, dc, t, LL, RR, plane));
          ms.push_back({sad, k, t, LL, RR});
        }
      }
      if (!explicitRd) {
        if (m == M_BOUND) boundLevels(x, y, n, gv, lvL, lvR);
        ms.push_back({0, m, gv, lvL, lvR});
      }
      ck(!ms.empty());
      sort(ms.begin(), ms.end(), [](const M& a, const M& b) { return a.sad == b.sad ? a.k < b.k : a.sad < b.sad; });
      int lim = min(trial <= 1 ? 1 : trial == 2 ? 3 : 4, int(ms.size()));
      if (local) {
        ms.resize(lim);
        ms.push_back({0, M_LINE, 0, 0, 0});
        ++lim;
      }
      Vegas save;
      save.p = this;
      save.snapshot(x, y, n);
      const bool trueRd = partRd || pixelRdoq || local;
      const double prior = trueRd ? io.rdBits() : 0.0;
      I opt = INT64_MAX;
      double bestRd = HUGE_VAL;
      int bm = ms[0].k, bg = ms[0].g, btx = 0, bL = ms[0].L, bR = ms[0].R;
      for (int j = 0; j < lim; j++) {
        for (int tx = 0; tx < (explicitRd ? 3 : 1); tx++) {
          if (!txValid(n, tx)) continue;
          save.restore(x, y, n);
          emit(ms[j].k, ms[j].g, tx, ms[j].L, ms[j].R);
          bool better;
          if (trueRd) {
            const double cost = rdObjective(blockSse(x, y, n), io.rdBits() - prior);
            better = cost < bestRd;
            if (better) bestRd = cost;
          } else {
            I sse = 0;
            for (int jj = 0; jj < n; jj++)
              for (int ii = 0; ii < n; ii++) {
                I e = I(rec[size_t(y + jj) * W + x + ii]) - src[size_t(y + jj) * W + x + ii];
                sse += e * e;
              }
            I bits = I(io.pos) + io.pending;
            const I cost = sse * 16 + I(q) * q * bits * 3;
            better = cost < opt;
            if (better) opt = cost;
          }
          if (better) { bm = ms[j].k; bg = ms[j].g; btx = tx; bL = ms[j].L; bR = ms[j].R; }
        }
      }
      save.restore(x, y, n);
      m = bm; gv = bg; type = btx; lvL = bL; lvR = bR;
    } else if (enc) {
      if (m == M_BOUND) boundLevels(x, y, n, gv, lvL, lvR);
      type = 0;
    }
    leafHistory(x, y, n, n, emit(m, gv, type, lvL, lvR));
  }

  // Rewind a single mode trial or save/restore a complete tree branch.
  // Blocks own only their reconstruction and 4x4 history cells; the coder
  // owns the partial tail and any bytes appended while trying that branch.
  struct Vegas {
    Pic* p;
    AC::Checkpoint state;
    vector<int> rect;
    vector<uint8_t> nzr, modes, railModes, lf, eefModes;
    vector<StepState> stepModes;
    array<int, 16> hits;
    array<int, 6> rectSplits;
    array<int, 4> templateCounts, adaptiveCounts;
    array<int, 3> adaptiveTypeCounts;
    array<int, 6> txCounts, railCounts, stepCounts;
    array<int, 2> railAxes;
    int splits, lines, geomUsed;
    I codedNz;
    double rectShapeBits, templateBits, adaptiveControlBits, adaptivePayloadBits;
    double railControlBits, railParameterBits, stepControlBits, stepParameterBits;
    void snapshot(int x, int y, int n, bool tree = false, size_t suffixFrom = SIZE_MAX, int bh = 0) {
      if (!bh) bh = n;
      state.save(p->io, suffixFrom);
      rect.resize(size_t(n) * bh);
      const int cells = n / 4, rows = bh / 4;
      nzr.resize(cells * rows);
      if (p->lfEdges.empty()) lf.clear(); else lf.resize(cells*rows);
      for (int j = 0; j < bh; ++j)
        std::copy_n(&p->rec[size_t(y + j) * p->W + x], n, &rect[size_t(j) * n]);
      if (p->rectDiag) {
        codedNz = p->codedNz;
        rectShapeBits = p->rectShapeBits;
        templateBits = p->templateBits;
        adaptiveControlBits = p->adaptiveControlBits;
        adaptivePayloadBits = p->adaptivePayloadBits;
        railControlBits = p->railControlBits;
        railParameterBits = p->railParameterBits;
        stepControlBits = p->stepControlBits;
        stepParameterBits = p->stepParameterBits;
      }
      if (p->txDiag) txCounts = p->txCounts;
      if (tree) {
        modes.resize(cells * rows);
        if (!p->eefMode.empty()) eefModes.resize(cells * rows);
        else eefModes.clear();
        if (!p->railModeMap.empty()) railModes.resize(cells * rows);
        else railModes.clear();
        if (!p->stepModeMap.empty()) stepModes.resize(cells * rows);
        else stepModes.clear();
        hits = p->hits;
        rectSplits = p->rectSplits;
        templateCounts = p->templateCounts;
        adaptiveCounts = p->adaptiveCounts;
        adaptiveTypeCounts = p->adaptiveTypeCounts;
        railCounts = p->railCounts;
        stepCounts = p->stepCounts;
        railAxes = p->railAxes;
        splits = p->splits;
        lines = p->lines;
        geomUsed = p->geomUsed;
      } else {
        modes.clear();
        railModes.clear();
        stepModes.clear();
        eefModes.clear();
      }
      for (int j = 0; j < rows; ++j) {
        const int idx = mapIdx(p->W, x, y + 4 * j);
        std::copy_n(&p->nz[idx], cells, &nzr[j * cells]);
        if (!lf.empty()) std::copy_n(&p->lfEdges[idx],cells,&lf[j*cells]);
        if (tree) std::copy_n(&p->modeMap[idx], cells, &modes[j * cells]);
        if (!eefModes.empty()) std::copy_n(&p->eefMode[idx], cells, &eefModes[j * cells]);
        if (!railModes.empty()) std::copy_n(&p->railModeMap[idx], cells, &railModes[j * cells]);
        if (!stepModes.empty()) std::copy_n(&p->stepModeMap[idx], cells, &stepModes[j * cells]);
      }
    }
    void restore(int x, int y, int n) const {
      state.restore(p->io);
      const int cells = n / 4, bh = int(rect.size()) / n;
      for (int j = 0; j < bh; ++j)
        std::copy_n(&rect[size_t(j) * n], n, &p->rec[size_t(y + j) * p->W + x]);
      for (int j = 0; j < bh / 4; ++j) {
        const int idx = mapIdx(p->W, x, y + 4 * j);
        std::copy_n(&nzr[j * cells], cells, &p->nz[idx]);
        if (!lf.empty()) std::copy_n(&lf[j*cells],cells,&p->lfEdges[idx]);
        if (!modes.empty()) std::copy_n(&modes[j * cells], cells, &p->modeMap[idx]);
        if (!eefModes.empty()) std::copy_n(&eefModes[j * cells], cells, &p->eefMode[idx]);
        if (!railModes.empty()) std::copy_n(&railModes[j * cells], cells, &p->railModeMap[idx]);
        if (!stepModes.empty()) std::copy_n(&stepModes[j * cells], cells, &p->stepModeMap[idx]);
      }
      if (p->rectDiag) {
        p->codedNz = codedNz;
        p->rectShapeBits = rectShapeBits;
        p->templateBits = templateBits;
        p->adaptiveControlBits = adaptiveControlBits;
        p->adaptivePayloadBits = adaptivePayloadBits;
        p->railControlBits = railControlBits;
        p->railParameterBits = railParameterBits;
        p->stepControlBits = stepControlBits;
        p->stepParameterBits = stepParameterBits;
      }
      if (p->txDiag) p->txCounts = txCounts;
      if (!modes.empty()) {
        p->hits = hits;
        p->rectSplits = rectSplits;
        p->templateCounts = templateCounts;
        p->adaptiveCounts = adaptiveCounts;
        p->adaptiveTypeCounts = adaptiveTypeCounts;
        p->railCounts = railCounts;
        p->stepCounts = stepCounts;
        p->railAxes = railAxes;
        p->splits = splits;
        p->lines = lines;
        p->geomUsed = geomUsed;
      }
    }
  };

  // Reuse checkpoint storage. Recursive partition calls descend by one size.
  struct Trials { Vegas entry, winner; };
  Trials templateTrials, railTrials, stepTrials, cflTrials, extraTrials, dqTrials, stTrials, subTrials, epTrials, wideTrials;
#include "secondary.inc"
#include "edge_pred.inc"
#include "tx_sub.inc"
#include "next_residual.inc"
#include "next_predict.inc"
  // Eight joint chroma predictions per vector. The scalar border path
  // clamps the surrounding luma samples individually.
  template<class Fit>
  bool fastJoint(int* pred,const Fit& f,int x,int y,int bw,int bh) const {
    if (!fastIntra || bw%8 || (f.k==1 && (!x || !y || x+bw>=w || y+bh>=h))) return false;
    const auto load=[](const uint16_t* p){
      auto a=_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p));
      return _mm256_srli_epi32(_mm256_add_epi32(a,_mm256_set1_epi32(4)),3);
    };
    auto round=[](__m256i a,int bits){
      auto z=_mm256_add_epi32(_mm256_abs_epi32(a),_mm256_set1_epi32(1<<(bits-1)));
      return _mm256_sign_epi32(_mm256_srli_epi32(z,bits),a);
    };
    auto bias=_mm256_set1_epi32(-f.a*f.u-f.b*f.v);
    for(int j=0;j<bh;++j)for(int i=0;i<bw;i+=8){
      size_t at=size_t(y+j)*w+x+i;
      auto p=lumaQ3->data()+at;
      auto z=load(p),v=z;
      if(f.k==1){
        auto rows=_mm256_add_epi32(load(p-w),load(p+w));
        auto cols=_mm256_add_epi32(load(p-1),load(p+1));
        v=round(_mm256_sub_epi32(_mm256_slli_epi32(z,2),_mm256_add_epi32(rows,cols)),2);
      }else if(f.k==2){
        auto d=_mm256_sub_epi32(z,_mm256_set1_epi32(512));
        v=_mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(d,d),_mm256_set1_epi32(256)),9);
      }else v=load(chromaUQ3->data()+at);
      auto d=_mm256_add_epi32(_mm256_mullo_epi32(z,_mm256_set1_epi32(f.a)),_mm256_mullo_epi32(v,_mm256_set1_epi32(f.b)));
      auto b=_mm256_add_epi32(round(_mm256_add_epi32(d,bias),8),_mm256_set1_epi32(f.dc));
      _mm256_storeu_si256((__m256i*)(pred+j*bw+i),_mm256_min_epi32(_mm256_max_epi32(b,_mm256_setzero_si256()),_mm256_set1_epi32(mx)));
    }
    return true;
  }
#define IPL_FAST_JOINT
#include "block_cfl.inc"
#undef IPL_FAST_JOINT
  std::array<Trials,4> partitionTrials;
  AC::Checkpoint quantTrial;

  // Cheap prediction cost of one block: SAD of the best of DC/V/H.  Used only for
  // the partition decision, which is then coded and re-derived identically.
  I sadOf(int x, int y, int n) const {
    int dc = dcOf(x, y, n);
    I best = INT64_MAX;
    for (int k = 0; k < 3; k++) {
      I s = 0;
      for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++)
          s += abs(src[size_t(y + j) * W + x + i] - pred(k, x, y, n, i, j, dc, 0, 0, 0));
      if (s < best) best = s;
    }
    return best;
  }

  // Encoder-side estimate of the cost of coding one block as a single leaf:
  // real transform + real quantisation + exact inverse, then
  //   J = SSE * 16 + lambda * estimated_bits
  // The bit estimate is deliberately simple (a fixed per-coefficient prior plus a
  // magnitude term) because this only drives the PARTITION decision; the actual
  // leaf coding still does a real arithmetic-coder trial for the mode.
  struct Est { I sse; I bits; int nz; };

  void partEstimate(int x, int y, int n, Est& out) const {
    // real transform of the DC/V/H-best prediction residual
    int dc = dcOf(x, y, n);
    int bestk = 0;
    I bestSad = INT64_MAX;
    for (int k = 0; k < 3; k++) {
      I s = 0;
      for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++)
          s += abs(src[size_t(y + j) * W + x + i] - pred(k, x, y, n, i, j, dc, 0, 0, 0));
      if (s < bestSad) { bestSad = s; bestk = k; }
    }
    int res[32 * 32], co[32 * 32], qs[32 * 32], pr[32 * 32];
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        pr[j * n + i] = pred(bestk, x, y, n, i, j, dc, 0, 0, 0);
        res[j * n + i] = src[size_t(y + j) * W + x + i] - pr[j * n + i];
      }
    qsFor(n, qs);
    fwdTx(n, 0, res, co, qs);
    int rc[32 * 32];
    invTx(n, 0, co, rc);
    I sse = 0;
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        int r = clampi(pr[j * n + i] + rc[j * n + i], 0, mx);
        I e = I(r) - src[size_t(y + j) * W + x + i];
        sse += e * e;
      }
    // crude rate prior: ~1.2 bit per non-zero coefficient + 0.6 bit per zero up to
    // the last non-zero, + 2 bits for the block header (mode+cbp).
    const uint16_t* zz = n == 4 ? ZZ4 : n == 8 ? ZZ8 : n == 16 ? ZZ16 : ZZ32;
    int last = -1, nzc = 0;
    for (int k = 0; k < n * n; k++)
      if (co[zz[k]]) { last = k; nzc++; }
    I bits = 2 + (last + 1) * 6 / 10 + nzc * 6 / 10;
    out.sse = sse;
    out.bits = bits;
    out.nz = nzc;
  }

  // Memoised wrapper: one entry per (level, block) so each block is estimated once.
  Est estCached(int x, int y, int n) const {
    // The same square can be visited under different local-tile branches,
    // with different top/left reconstructions. Do not reuse a stale proxy.
    if (flags & F_LOCAL_LINE) {
      Est e;
      partEstimate(x, y, n, e);
      return e;
    }
    size_t key = size_t(y) * size_t(W) + size_t(x) + size_t(n) * 100000000ull;
    auto it = memo.find(key);
    if (it != memo.end()) return it->second;
    Est e;
    partEstimate(x, y, n, e);
    memo.emplace(key, e);
    return e;
  }
  mutable std::unordered_map<size_t, Est> memo;

  enum Split { SPLIT_NONE, SPLIT_QUAD, SPLIT_H, SPLIT_V };

  int codeSplit(int n, int want) {
    NtPhaseScope ntPartitionScope(io.ntTrace, ntSplit);
    io.bucket = B_SPLIT;
    const int s = sizeCls(n);
    if (!io.bit(cxSplit(s), want != SPLIT_NONE)) return SPLIT_NONE;
    if (!(flags & F_RECT)) return SPLIT_QUAD;
    const double before = rectDiag ? io.cost[B_SPLIT] : 0.0;
    const int binary = io.bit(CX_RECT_BINARY + s - 1, want >= SPLIT_H);
    const int split = binary ? SPLIT_H + io.bit(CX_RECT_AXIS + s - 1, want == SPLIT_V) : SPLIT_QUAD;
    if (rectDiag) rectShapeBits += io.cost[B_SPLIT] - before;
    return split;
  }

  bool binarySplit(int x, int y, int n, int split, double prior = 0, double best = HUGE_VAL) {
    const int axis = split == SPLIT_V;
    const int bw = axis ? n / 2 : n, bh = axis ? n : n / 2;
    ++rectSplits[2 * (sizeCls(n) - 1) + axis];
    for (int child = 0; child < 2; ++child) {
      // The first half's distortion and committed rate bound the split cost.
      if (enc && best != HUGE_VAL &&
          rdObjective(child ? blockSse(x, y, bw, bh) : 0, io.rdBits() - prior) >= best)
        return false;
      const int xx = x + child * axis * bw, yy = y + child * (1 - axis) * bh;
      I sum = 0;
      for (int i = 0; i < bw; ++i) sum += ref(xx + i, yy - 1);
      for (int j = 0; j < bh; ++j) sum += ref(xx - 1, yy + j);
      const int dc = rnd(sum, bw + bh);
      if (flags & F_TEMPLATE) chromaLeaf(xx, yy, bw, bh, dc, M_DC);
      else {
        int pr[512];
        fill_n(pr, bw * bh, dc);
        codeLeaf(xx, yy, bw, bh, 0, pr);
        leafHistory(xx, yy, bw, bh, M_DC);
      }
    }
    return true;
  }

  // Try leaf, quadtree and (optionally) both terminal 2:1 splits from the
  // same causal state. Children of the quad branch are locally greedy.
  void rdTree(int x, int y, int n) {
    int splitHint=partitionHint(x,y,n);
    // Compare a shared direction to the sum of independent 8x8 choices.
    // On chroma use the already available activity range instead.
    if(screen>=6 && n==32){
      auto h=hint(x,y,n);
      splitHint=(h && screen==6 && h->span>q && h->runner>1)?2:1;
      if((ties&2) && h){
        // Expand structure, keep coherent ramps together.
        bool edge=h->cls==2 || h->cls==3;
        splitHint=h->span>q/2 && (h->angle>24 || (edge && h->runner>8 && h->span>q))?2:1;
      }
    }else if (fastIntra && bank && (n==32 || n==16)) {
      if (auto h=hint(x,y,n)) {
        const bool split=n==32 ?
          (h->cls<=1 ? h->win : h->span<=q ? h->angle>18 : h->runner>1) :
          (h->span<=6*q ? h->angle>64 && h->cls>=2 :
           h->cls==3 || (h->cls==2 && h->runner<=192));
        splitHint=split?2:1;
        // Reopen ambiguous 16x16 nodes for causal leaf vs child comparison.
        if (n==16 && sift16 && h->span>3*q) {
          if (sift16==1 ? h->cls>=2 : h->cls==3 && h->span>4*q && h->span<=10*q)
            splitHint=0;
        }
      }
    }
    if(ties && fastIntra && bank && n==16){
      if(auto h=hint(x,y,n)){
        bool edge=h->cls==2 || h->cls==3;
        if((ties&2) && screen>=6 && edge && h->span>2*q){
          splitHint=(h->angle>32 || (h->cls==3 && h->span>4*q))?2:1;
        }
        if((ties&16) && edge && h->nearTie && h->span>2*q){
          splitHint=0;
          ++routes[25];
        }
      }
    }
    if (screen && bank && n==16 && !splitHint && oy+y+16<=pipe2::H/64*64) {
      if(auto h=hint(x,y,n)){
        // Only strong votes pre-empt the causal search on uncertain edges.
        if(h->copy<(screen>=3?63:48) && h->span<=4*q)splitHint=1;
        else if(h->copy>(screen>=3?75:110) && h->span>5*q)splitHint=2;
        if(splitHint)++routes[24];
      }
    }
    if (fastIntra && !bank && n==32 && activity.cells) {
      auto b=activity.block(x,y,n,n);
      splitHint=screen==4?1:b.high-b.low>q*2?2:1;
    }
    if (!splitHint && candidate>=2 && (n==16 || n==32)) {
      if(auto a=hint(x,y,n)){
        if(candidate==9){
          if(a->split==1 && a->certain)splitHint=1;
        }else if (candidate>=7){
          if (a->split==2 && a->span>3*q) splitHint=2;
        }else if (a->split==1 && (a->certain || candidate>=4)) splitHint=1;
        else if (a->split==2 && candidate>=3 && a->span>3*q) splitHint=2;
        else if (candidate>=4 && (cautious || candidate==4)) splitHint=a->split==3?1:2;
        if(splitHint)++routes[24];
      }
    }
    if (splitHint==2 || (splitHint!=1 && forceFastQuad(x,y,n))) {
      codeSplit(n,SPLIT_QUAD);
      ++splits;
      for (int j=0; j<n; j+=n/2) for (int i=0; i<n; i+=n/2) node(x+i,y+j,n/2);
      return;
    }
    if (splitHint==1 || n <= rdMinLeaf || flatLeaf(x,y,n) || endFastTree(x,y,n)) {
      codeSplit(n, SPLIT_NONE);
      leaf(x, y, n);
      return;
    }
    const bool searchRect = (flags & F_RECT) && proposeRect;
    auto& entry = partitionTrials[sizeCls(n)].entry;
    auto& winner = partitionTrials[sizeCls(n)].winner;
    entry.p = winner.p = this;
    entry.snapshot(x, y, n, true);
    const double prior = io.rdBits();
    codeSplit(n, SPLIT_NONE);
    leaf(x, y, n);
    double best = rdObjective(blockSse(x, y, n), io.rdBits() - prior);
    if(candidate==8 && (n==16 || n==32)){
      auto h=hint(x,y,n);
      if(h && h->split==1 && h->certain && best<=double(n*n)*q*q/12){
        ++routes[25];return;
      }
    }
    if (route && earlyLeaf(x,y,n,best)) return;
    if ((route&256) && !bank && best<=double(n*n)*q*q/36)return;
    if (fastPath && best <= double(n*n)*q*q/22) return;
    if (!relaxPartition && fastPartition && best <= double(n*n)*q*q/(speedBudget==5 ? 14 : 32)) return;
    winner.snapshot(x, y, n, true, entry.state.pos / 8);
    entry.restore(x, y, n);
    codeSplit(n, SPLIT_QUAD);
    ++splits;
    auto tryQuad = [&] {
      I dist = 0;
      for (int j = 0; j < n; j += n / 2)
        for (int i = 0; i < n; i += n / 2) {
          // Already committed child SSE cannot be improved by later children.
          if (rdObjective(dist, io.rdBits() - prior) >= best) return HUGE_VAL;
          node(x + i, y + j, n / 2);
          dist += blockSse(x + i, y + j, n / 2);
        }
      return rdObjective(dist, io.rdBits() - prior);
    };
    if (double score = tryQuad(); score < best) {
      if (!searchRect) return;
      winner.snapshot(x, y, n, true, entry.state.pos / 8);
      best = score;
    }
    if (searchRect) for (int split : {SPLIT_H, SPLIT_V}) {
      if (!tryLineSplit(x,y,n,split)) continue;
      entry.restore(x, y, n);
      codeSplit(n, split);
      ++splits;
      if (!binarySplit(x, y, n, split, prior, best)) continue;
      const double score = rdObjective(blockSse(x, y, n), io.rdBits() - prior);
      if (score < best) {
        // V is the last branch; if it wins the state is already committed.
        if (split == SPLIT_V) return;
        winner.snapshot(x, y, n, true, entry.state.pos / 8);
        best = score;
      }
    }
    winner.restore(x, y, n);
  }

  void node(int x, int y, int n) {
    if (partRd && (flags & 4) && n > 4) {
      rdTree(x, y, n);
      return;
    }
    int split = 0;
    if ((flags & 4) && n > 4) {
      if (enc) {
        // Compare the estimated J of coding this block whole vs. as four children.
        // This is what lets a smooth gradient stay in one big block instead of
        // being shredded into 4x4 leaves.  partEstimate() is memoised so the
        // recursion stays O(#blocks) instead of O(#blocks * depth).
        Est whole = estCached(x, y, n);
        Est kids{0, 0, 0};
        for (int j = 0; j < n; j += n / 2)
          for (int i = 0; i < n; i += n / 2) {
            Est e = estCached(x + i, y + j, n / 2);
            kids.sse += e.sse;
            kids.bits += e.bits;
            kids.nz += e.nz;
          }
        kids.bits += I(q) * 4;                    // 4 extra split/mode flags
        I jw = whole.sse * 16 + I(q) * q * whole.bits * 3;
        I jk = kids.sse * 16 + I(q) * q * kids.bits * 3;
        split = jk < jw ? 1 : 0;
      }
      split = codeSplit(n, split);
    }
    splits += split != SPLIT_NONE;
    if (split == SPLIT_QUAD) {
      for (int j = 0; j < n; j += n / 2)
        for (int i = 0; i < n; i += n / 2) node(x + i, y + j, n / 2);
    } else if (split != SPLIT_NONE) {
      binarySplit(x, y, n, split);
    } else {
      leaf(x, y, n);
    }
  }

  // A local tile can switch from four legacy 32x32 roots to four 64x16
  // stripes. Even with no line on a stripe, its four 16x16 roots are parsed.
  void normalTile(int x, int y) {
    for (int j = 0; j < 64; j += 32)
      for (int i = 0; i < 64; i += 32) node(x + i, y + j, 32);
  }

  void codeStripe(int x, int y, Fit t) {
    io.bucket = B_GEOM;
    t.on = io.bit(CX_LOCAL_ON + (y % 64) / 16, t.on);
    if (t.on) {
      t.a = int16_t(io.fixed(CX_LOCAL_A, 4, t.a));
      t.b = int16_t(io.fixed(CX_LOCAL_B, 4, t.b));
      t.L = io.fixed(CX_LOCAL_L, d, t.L);
      t.R = io.fixed(CX_LOCAL_R, d, t.R);
      ck(t.L != t.R);
      ++lines;
    }
    const int oldHits = hits[M_LINE];
    localLine = t;
    for (int i = 0; i < 64; i += 16) node(x + i, y, 16);
    if (t.on && hits[M_LINE] > oldHits) ++geomUsed;
    localLine = {};
  }

  void rdStripe(int x, int y, const Fit& proposed) {
    if (!proposed.on) {
      codeStripe(x, y, {});
      return;
    }
    Vegas entry, plain;
    entry.p = plain.p = this;
    entry.snapshot(x, y, 64, true, SIZE_MAX, 16);
    const double prior = io.rdBits();
    codeStripe(x, y, {});
    const double off = rdObjective(blockSse(x, y, 64, 16), io.rdBits() - prior);
    plain.snapshot(x, y, 64, true, entry.state.pos / 8, 16);
    entry.restore(x, y, 64);
    codeStripe(x, y, proposed);
    const double on = rdObjective(blockSse(x, y, 64, 16), io.rdBits() - prior);
    if (geomUsed == plain.geomUsed || on >= off) plain.restore(x, y, 64);
  }

  int tileFlag(int on) {
    io.bucket = B_GEOM;
    return io.bit(CX_LOCAL_TILE, on);
  }

  void localTile(int x, int y) {
    if (!enc) {
      if (tileFlag(0)) {
        for (int j = 0; j < 64; j += 16) codeStripe(x, y + j, {});
      } else normalTile(x, y);
      return;
    }
    array<Fit, 4> proposals{};
    bool have = false;
    if (proposeLocalLine)
      for (int j = 0; j < 4; ++j) {
        proposals[j] = fitLocalLine(x, y + 16 * j);
        have |= proposals[j].on != 0;
      }
    if (!have) {
      tileFlag(0);
      normalTile(x, y);
      return;
    }
    Vegas entry, plain;
    entry.p = plain.p = this;
    entry.snapshot(x, y, 64, true);
    const double prior = io.rdBits();
    tileFlag(0);
    normalTile(x, y);
    const double off = rdObjective(blockSse(x, y, 64), io.rdBits() - prior);
    plain.snapshot(x, y, 64, true, entry.state.pos / 8);
    entry.restore(x, y, 64);
    tileFlag(1);
    I dist = 0;
    for (int j = 0; j < 64; j += 16) {
      if (rdObjective(dist, io.rdBits() - prior) >= off) {
        plain.restore(x, y, 64);
        return;
      }
      rdStripe(x, y + j, proposals[j / 16]);
      dist += blockSse(x, y + j, 64, 16);
    }
    if (geomUsed == plain.geomUsed || rdObjective(dist, io.rdBits() - prior) >= off)
      plain.restore(x, y, 64);
  }

  // ------------------------------------------------------- loop filtering ----
  // Optional decoder-side deblocking/smoothing of the reconstructed plane.  This
  // is the direct analogue of what the AOM anchor actually does to a chroma plane:
  // it suppresses the quantisation noise that a PSNR metric does not reward enough
  // to pay for.  The filter is deterministic and driven only by already decoded
  // samples, so the decoder reproduces it exactly.  Blocking strength is derived
  // from the quantiser, never from the source.
  void loopFilter() {
    if (!(flags & 64)) return;
    // One pass of a 5-tap [1 2 1] / 4 separable smoothing, applied only where the
    // local 3x3 range is small (so real edges survive).  The overall weight is
    // 1/4 of the smoothing delta, which is gentle enough not to destroy detail.
    int th = max(1, q / 4);
    vector<int> tmp(rec.size());
    auto at = [&](int x, int y) {
      int cx = clampi(x, 0, W - 1), cy = clampi(y, 0, H - 1);
      return rec[size_t(cy) * W + cx];
    };
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        int c = rec[size_t(y) * W + x];
        int l = at(x - 1, y), r = at(x + 1, y), u = at(x, y - 1), d = at(x, y + 1);
        int gmax = max(max(abs(l - c), abs(r - c)), max(abs(u - c), abs(d - c)));
        if (gmax > th) { tmp[size_t(y) * W + x] = c; continue; }
        // weighted average, weight of the centre is 3/4, neighbours 1/16 each
        tmp[size_t(y) * W + x] = (12 * c + l + r + u + d + 8) / 16;
      }
    for (size_t i = 0; i < rec.size(); i++) rec[i] = clampi(tmp[i], 0, mx);
  }

#include "aq.inc"
#include "region_lambda.inc"
#include "long64.inc"
#include "macro_residual.inc"
#include "surface.inc"
#include "color_field.inc"
  std::function<void(int)> rowSync;
  void run() {
    const bool deltaQ=lumaExperiment && (experiment & X_AQ);
    const int baseQ=q,defaultLambda=rdLambdaQ8;
    if (deltaQ) aqMap.assign(size_t(W/64)*(H/64),0);
    buildModeList();
    if (surfaceMode==3) startField();
    else if (surfaceMode) startSurface();
    int nstripe = (W + 63) / 64;
    line.assign(nstripe, Fit{});
    if (flags & 16)
      for (int x = 0; x < W; x += 64) lineHeader(x);
    for (int y = 0; y < H; y += 64)
      for (int x = 0; x < W; x += 64) {
        if(!x && rowSync) rowSync(y);
        if(io.sparseUndo)io.undo.clear();
        size_t start=io.pos;
        if(route)tuneRegion(x,y,defaultLambda);
        if (surfaceMode==3 ? emitField(x,y) : surfaceMode && emitSurface(x,y)) continue;
        if (regional) rdLambdaQ8=regionLambda(x,y,defaultLambda);
        if (deltaQ) setAq(x,y,baseQ);
        if (macroEnabled(x,y)) macroTrial(x,y);
        else if (flags & F_LOCAL_LINE) localTile(x, y);
        else {
          if ((flags & 16) && line[x / 64].on) geomUsed++;
          normalTile(x, y);
        }
        if (blockTrace.is_open()) if(auto h=hint(x,y,64))
          blockTrace<<x+ox<<','<<y+oy<<','<<int(h->cls)<<','<<h->span<<','<<int(h->first)<<','<<int(h->nearTie)<<','<<int(h->win)<<','<<io.pos-start<<','<<blockSse(x,y,64)<<','<<stepCounts[1]+stepCounts[4]<<'\n';
        if (colorAudit.is_open()) colorAudit<<x<<','<<y<<",64,0,"<<io.pos-start<<','<<int(modeMap[mapIdx(W,x,y)])<<'\n';
      }
    q=baseQ;
    rdLambdaQ8=defaultLambda;
    loopFilter();
    if (enc) io.flushEnc();
  }

  V pixels() const {
    V v;
    int s = d == 8 ? 1 : 2;
    v.reserve(size_t(w) * h * s);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) putLE(v, uint32_t(rec[size_t(y) * W + x]), s);
    return v;
  }
};

// ------------------------------------------------------------------- main ----
static constexpr char MAGIC[4] = {'I', 'P', 'C', '1'};
static constexpr int HDR_V1 = 23, HDR_V2 = 27, HDR_V3 = 28, HDR_V5 = 29;
static constexpr size_t CRC_OFFSET = 19;

struct ChromaTag {
  // H.273 matrix/transfer IDs; matrix also fixes the primaries in this profile.
  int matrix = 0, transfer = 0, component = 0, full = 0;
  bool valid(int depth) const {
    if (component < 0 || component > 1 || full < 0 || full > 1) return false;
    return (matrix == 1 && (transfer == 1 || transfer == 13)) ||
           (matrix == 14 && depth >= 10 && (transfer == 16 || transfer == 18));
  }
  const char* modelName() const { return matrix == 14 ? "ictcp" : "bt709"; }
  const char* componentName() const { return matrix == 14 ? (component ? "cp" : "ct") : (component ? "v" : "u"); }
  const char* transferName() const {
    switch (transfer) {
      case 16: return "pq";
      case 18: return "hlg";
      case 13: return "srgb";
      default: return "bt709";
    }
  }
};

static ChromaTag tagArgs(const char* const* arg, int depth) {
  string model(arg[0]), comp(arg[1]), transfer(arg[2]), range(arg[3]);
  ChromaTag tag;
  if (model == "bt709") {
    tag.matrix = 1;
    ck(comp == "u" || comp == "v");
    tag.component = comp == "v";
  } else {
    ck(model == "ictcp" && (comp == "ct" || comp == "cp"));
    tag.matrix = 14;
    tag.component = comp == "cp";
  }
  tag.transfer = transfer == "bt709" ? 1 : transfer == "srgb" ? 13 :
                 transfer == "pq" ? 16 : transfer == "hlg" ? 18 : 0;
  ck(range == "full" || range == "limited");
  tag.full = range == "full";
  ck(tag.valid(depth));
  return tag;
}

struct Header {
  int version, d, f, qm, w, h, q, tools, qmProfile;
  size_t size;
  ChromaTag tag;
  bool tagged;
};

static uint32_t taggedCrc(const V& b) {
  // CRC over the whole v2/v3 stream except the four-byte CRC field.
  return ~crc32part(crc32part(~0u, b, 0, CRC_OFFSET), b, HDR_V1, b.size());
}

static Header readHeader(const V& b) {
  ck(b.size() >= HDR_V1 && !memcmp(b.data(), MAGIC, 4));
  int version = b[4];
  ck((version >= 1 && version <= 3) || version == 5 || version == 15 || version == 16);
  size_t size = version == 1 ? HDR_V1 : version == 2 ? HDR_V2 : version == 3 ? HDR_V3 : HDR_V5;
  uint32_t plen = getLE(b, 15, 4);
  ck(b.size() >= size && plen >= 4 && b.size() - size == plen);
  ck((version == 1 ? crc32(b, size) : taggedCrc(b)) == getLE(b, CRC_OFFSET, 4));
  Header h{version, b[5], int(getLE(b, 6, 2)), b[8], int(getLE(b, 9, 2)),
           int(getLE(b, 11, 2)), int(getLE(b, 13, 2)), version >= 3 ? b[27] : 0,
           version == 5 || version == 15 || version == 16 ? b[28] : 0, size, {}, false};
  ck(validFlags(h.f) && (version < 3 || validRail(h.f, h.tools)));
  if (version == 5 || version == 15 || version == 16) {
    ck(validQmProfile(h.qmProfile,h.d,h.f,h.qm,h.tools) && (h.qmProfile == 5) == (version == 15) &&
       (h.qmProfile == 6) == (version == 16));
    if (version == 15 || version == 16) ck(getLE(b,23,4) == 0);
  }
  if (version > 1) {
    h.tagged = version == 2 || getLE(b, 23, 4) != 0;
    if (h.tagged) {
      h.tag = {b[23], b[24], b[25], b[26]};
      ck(h.tag.valid(h.d));
    }
  }
  return h;
}

static V wrap(const Pic& p, const ChromaTag* tag, int flags, const V& payload, int tools = -1) {
  ck(payload.size() <= UINT32_MAX);
  if (tools < 0) tools = p.railTools;
  ck(!p.qmProfile || validQmProfile(p.qmProfile, p.d, flags, p.qm, tools));
  const int version = p.qmProfile == 5 ? 15 : p.qmProfile == 6 ? 16 : p.qmProfile ? 5 : tools ? 3 : tag ? 2 : 1;
  V o(MAGIC, MAGIC + 4);
  o.reserve((version == 5 || version == 15 || version == 16 ? HDR_V5 : version == 3 ? HDR_V3 : version == 2 ? HDR_V2 : HDR_V1) + payload.size());
  o.push_back(uint8_t(version));
  o.push_back(uint8_t(p.d));
  putLE(o, uint32_t(flags), 2);
  putLE(o, uint32_t(p.qm), 1);
  putLE(o, uint32_t(p.w), 2);
  putLE(o, uint32_t(p.h), 2);
  putLE(o, uint32_t(p.q), 2);
  putLE(o, uint32_t(payload.size()), 4);
  putLE(o, version == 1 ? crc32(payload) : 0, 4);
  if (version > 1) {
    if (tag) {
      for (int v : {tag->matrix, tag->transfer, tag->component, tag->full}) o.push_back(uint8_t(v));
    } else putLE(o, 0, 4);
  }
  if (version >= 3) o.push_back(uint8_t(tools));
  if (version == 5 || version == 15 || version == 16) o.push_back(uint8_t(p.qmProfile));
  o.insert(o.end(), payload.begin(), payload.end());
  if (version != 1) {
    uint32_t crc = taggedCrc(o);
    for (int n = 0; n < 4; n++) o[CRC_OFFSET + n] = uint8_t(crc >> (8 * n));
  }
  return o;
}

// Experimental A/B helpers re-emit exact reconstruction decisions. They do
// not use a source plane, forward transform, quantizer, or RD search.
enum class RecodeKind { Near, RailModel, StepModel };
static void recode(const char* input, const char* output, RecodeKind kind) {
  const V bytes = loadFile(input);
  const Header h = readHeader(bytes);
  ck(h.version <= 3 && (h.f & F_REVERSE_COEFF));
  const bool near = kind == RecodeKind::Near;
  const int flags = near ? h.f ^ F_NEAR_COEFF : h.f;
  const int tools = h.tools ^ (near ? 0 : kind == RecodeKind::RailModel ? T_RAIL_MODEL : T_STEP_MODEL);
  if (!near) ck(h.version == 3 && validRail(h.f, tools));
  AC dest(true, {}, contextsFor(flags, tools));
  Pic p(h.w, h.h, h.d, h.q, h.f, h.qm, false, V(bytes.begin() + h.size, bytes.end()), h.tools);
  p.io.mirror = &dest;
  p.mirrorNear = near;
  if (kind == RecodeKind::RailModel) {
    p.railMirrorTools = tools;
    if (p.railModeMap.empty()) p.railModeMap.resize(p.modeMap.size(), 0);
  } else if (kind == RecodeKind::StepModel) {
    p.stepMirrorTools = tools;
    if (p.stepModeMap.empty()) p.stepModeMap.resize(p.modeMap.size());
  }
  p.io.measureCost = dest.measureCost = true;
  p.run();
  dest.flushEnc();
  saveFile(output, wrap(p, h.tagged ? &h.tag : nullptr, flags, dest.b, tools));
  cout.precision(12);
  auto costs = [](const AC& a) {
    cout << '[';
    for (int i = 0; i < NBUCKET; ++i) { if (i) cout << ','; cout << a.cost[i]; }
    cout << ']';
  };
  if (!near) cout << "{\"tools_in\":" << h.tools << ",\"tools_out\":" << tools;
  else cout << "{\"flags_in\":" << h.f << ",\"flags_out\":" << flags;
  cout << ",\"source_cost\":";
  costs(p.io);
  cout << ",\"dest_cost\":";
  costs(dest);
  cout << "}\n";
}

static void printCounts(const Pic& p) {
  for (int n : p.hits) cout << n << ' ';
  cout << p.splits << ' ' << p.lines << ' ' << p.geomUsed;
  if (p.flags & F_RECT) for (int n : p.rectSplits) cout << ' ' << n;
  if (p.flags & F_TEMPLATE) for (int n : p.templateCounts) cout << ' ' << n;
  if (p.flags & F_ADAPT) for (int n : p.adaptiveCounts) cout << ' ' << n;
  if (p.railTools) for (int n : p.railCounts) cout << ' ' << n;
  if (p.railTools & T_STEP) for (int n : p.stepCounts) cout << ' ' << n;
}

int main(int ac, char** av) {
  try {
    string cmd = ac > 1 ? av[1] : "";
    const bool qmTrellis = cmd == "enc-v5-trellis";
    const bool v5 = qmTrellis || cmd == "enc-v5";
    if (v5 || cmd == "enc" || cmd == "enc-tagged" || cmd == "enc-v3" || cmd == "enc-v3-tagged") {
      const bool tagged = cmd == "enc-tagged" || cmd == "enc-v3-tagged";
      const bool v3 = v5 || cmd == "enc-v3" || cmd == "enc-v3-tagged";
      ck(ac == (tagged ? 15 : 11) + v3 + v5);
      int w = stoi(av[2]), h = stoi(av[3]), d = stoi(av[4]), q = stoi(av[5]);
      int f = stoi(av[6]), qm = stoi(av[7]);
      int tools = v3 ? stoi(av[8]) : 0;
      ck(!v3 || validRail(f, tools));
      ChromaTag tag = tagged ? tagArgs(av + 8 + v3, d) : ChromaTag{};
      const int profile = v5 ? stoi(av[9]) : 0;
      ck(!v5 || validQmProfile(profile, d, f, qm, tools));
      int arg = (tagged ? 12 : 8) + v3 + v5;
      Pic p(w, h, d, q, f, qm, true, {}, tools, profile);
      if (qmTrellis) {
        ck((profile == 1 || profile == 5) && d == 10 && p.rd && p.partRd && p.pixelRdoq && !p.searchTx && !p.searchRailTx);
        p.residualSearch = 1;
      }
      p.input(loadFile(av[arg]));
      p.run();
      saveFile(av[arg + 1], wrap(p, tagged ? &tag : nullptr, p.flags, p.io.b));
      saveFile(av[arg + 2], p.pixels());
      printCounts(p);
      if (p.io.measureCost) {
        cout << " COST";
        for (double bits : p.io.cost) cout << ' ' << bits;
        if (p.rectDiag) {
          cout << " RECT_DIAG " << p.codedNz << ' ' << p.rectShapeBits;
          if (p.flags & F_TEMPLATE) cout << " TPL_DIAG " << p.templateBits;
          if (p.flags & F_ADAPT) {
            cout << " ADAPT_DIAG " << p.adaptiveControlBits << ' ' << p.adaptivePayloadBits;
            for (int n : p.adaptiveTypeCounts) cout << ' ' << n;
          }
          if (p.txDiag) {
            cout << " TX_DIAG";
            for (int n : p.txCounts) cout << ' ' << n;
          }
          if (p.railTools) {
            cout << " RAIL_DIAG " << p.railControlBits << ' ' << p.railParameterBits;
            for (int n : p.railAxes) cout << ' ' << n;
          }
          if (p.railTools & T_STEP)
            cout << " STEP_DIAG " << p.stepControlBits << ' ' << p.stepParameterBits;
        }
      } else cout << ' ';
      cout << '\n';
      return 0;
    }
    if (cmd == "recode-near" || cmd == "recode-rail-model" || cmd == "recode-step-model") {
      ck(ac == 4);
      const auto kind = cmd == "recode-near" ? RecodeKind::Near :
                        cmd == "recode-rail-model" ? RecodeKind::RailModel : RecodeKind::StepModel;
      recode(av[2], av[3], kind);
      return 0;
    }
    if (cmd == "dec" || cmd == "info" || cmd == "dec-trace") {
      const bool info = cmd == "info", tracing = cmd == "dec-trace";
      ck(ac == (info ? 3 : tracing ? 5 : 4));
      V b = loadFile(av[2]);
      const Header h = readHeader(b);
      if (tracing) ntValidateInput(h.version, h.d, h.f, h.qm, h.tools, h.tagged);
      if (info) {
        cout << "{\"version\":" << h.version << ",\"width\":" << h.w << ",\"height\":" << h.h
             << ",\"depth\":" << h.d << ",\"flags\":" << h.f << ",\"qm\":" << h.qm
             << ",\"q\":" << h.q;
        if (h.version >= 3) cout << ",\"tools\":" << h.tools;
        if (h.version == 5 || h.version == 15 || h.version == 16) cout << ",\"qm_profile\":" << h.qmProfile;
        if (h.tagged) {
          cout << ",\"matrix\":\"" << h.tag.modelName() << "\",\"component\":\"" << h.tag.componentName()
               << "\",\"primaries\":\"" << (h.tag.matrix == 14 ? "bt2020" : "bt709")
               << "\",\"transfer\":\"" << h.tag.transferName() << "\",\"range\":\""
               << (h.tag.full ? "full" : "limited") << '"';
        }
        cout << "}\n";
        return 0;
      }
      V pay(b.begin() + h.size, b.end());
      Pic p(h.w, h.h, h.d, h.q, h.f, h.qm, false, move(pay), h.tools, h.qmProfile);
      NtTrace trace;
      if (tracing) p.io.ntTrace = &trace;
      p.run();
      if (tracing) trace.finish(av[4], p.io.b, p.io.pos);
      saveFile(av[3], p.pixels());
      printCounts(p);
      cout << '\n';
      return 0;
    }
    throw runtime_error(
        "usage: ipc1 enc W H DEPTH Q FLAGS QM in.raw out.ipc1 recon.raw\n"
        "       ipc1 enc-tagged W H DEPTH Q FLAGS QM MODEL COMPONENT TRANSFER RANGE in.raw out.ipc1 recon.raw\n"
        "       ipc1 enc-v3 W H DEPTH Q FLAGS QM TOOLS in.raw out.ipc1 recon.raw\n"
        "       ipc1 enc-v3-tagged W H DEPTH Q FLAGS QM TOOLS MODEL COMPONENT TRANSFER RANGE in.raw out.ipc1 recon.raw\n"
        "       ipc1 enc-v5 W H DEPTH Q 31493 2 111 PROFILE in.raw out.ipc1 recon.raw\n"
        "       ipc1 dec in.ipc1 out.raw | ipc1 info in.ipc1\n"
        "       ipc1 recode-near in.ipc1 out.ipc1 | ipc1 recode-rail-model in.ipc1 out.ipc1");
  } catch (exception& e) {
    cerr << e.what() << '\n';
    return 1;
  }
}
