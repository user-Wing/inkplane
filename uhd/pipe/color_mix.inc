// Adaptive combination of the existing syntax prior with causal bit counts.
// Q8 log odds via an integer exponential table shared by reader and writer.
struct ColorMix {
  static constexpr int K=10;
  struct Count {
    unsigned short z=0,n=0;
    void add(int x) {
      if (n>=1024) {z=(z+1)/2;n=(n+1)/2;}
      z+=!x;++n;
    }
  };
  struct Odds {
    array<int,4096> stretch{};
    array<int,4097> squash{};
    Odds() {
      I e=1LL<<24;
      for (int j=0;j<=2048;++j) {
        int p=int((4096LL*(1<<24))/(e+(1<<24)));
        squash[2048+j]=4096-p;squash[2048-j]=p;
        e+=(e+128)/256;
      }
      int j=0;
      for (int v=1;v<4096;++v) {
        while (j<4096 && squash[j]<v) ++j;
        stretch[v]=j-2048;
      }
    }
  };
  static const Odds& tables() {static const Odds o;return o;}
  // The largest numerator is 4096 * 1027. Rounding the reciprocal
  // upward at bit 33 adds less than 1 / 1027 to any exact quotient.
  static uint32_t probability(uint32_t numerator,unsigned divisor) {
    static const auto reciprocal=[] {
      array<uint32_t,1028> lut{};
      for (uint64_t k=3;k<lut.size();++k) lut[k]=uint32_t(((1ull<<33)+k-1)/k);
      return lut;
    }();
    return uint32_t((uint64_t(numerator)*reciprocal[divisor])>>33);
  }
  bool vectorMix=false;
  vector<Count> counts;
  vector<unsigned> local;
  unsigned prev=0,history=0;
  unsigned last=NBUCKET;
  using Wts=array<int,K>;
  array<Wts,NBUCKET> shared{};
  vector<Wts> contexts;
  Wts features{};
  int group=0;
  explicit ColorMix(int n):counts(8*32768),local(n),contexts(1024) {}
  static unsigned hash(unsigned x) {return (x*2654435761u)>>17;}
  int predict(unsigned c,int b,int pr,array<unsigned,8>& keys) {
    unsigned z=local[c],band=unsigned(pr)>>8;
    keys={hash(c),hash(c*257+prev),hash(8*c+(z&7)),hash(16*c+(history&15)),
          hash(256*c+(history&255)),hash(64*c+band*4+(z&3)),
          hash((b*16+band)*256+(history&255)),hash((b*16+last)*256+(prev&255))};
    auto& o=tables();
    group=int(hash(c)>>5);
    int base=o.stretch[clampi(pr,1,4095)];
    features[0]=256;features[1]=base;
    for (int j=0;j<8;++j) {
      auto a=counts[32768*j+keys[j]];
      int p=vectorMix ? probability(a.z*4096+pr*3,a.n+3) : (a.z*4096+pr*3)/(a.n+3);
      features[j+2]=o.stretch[clampi(p,1,4095)]-base;
    }
    int sum=base*4096;
    if (vectorMix) {
      auto load=[](const int* a) { return _mm256_loadu_si256((const __m256i*)a); };
      auto w=_mm256_add_epi32(load(shared[b].data()+2),load(contexts[group].data()+2));
      auto z=_mm256_mullo_epi32(w,load(features.data()+2));
      auto partial=_mm_add_epi32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
      partial=_mm_hadd_epi32(partial,partial);
      sum+=_mm_cvtsi128_si32(_mm_hadd_epi32(partial,partial));
    }
    for (int j=0;j<(vectorMix?2:K);++j) sum+=features[j]*(shared[b][j]+contexts[group][j]);
    return clampi(o.squash[clampi(2048+rnd(sum,4096),0,4096)],1,4095);
  }
  void update(unsigned c,int b,int pr,int x,const array<unsigned,8>& keys) {
    const int err=(x?0:4096)-pr;
    if (vectorMix) {
      auto load=[](const int* a) { return _mm256_loadu_si256((const __m256i*)a); };
      auto clip=[](__m256i v,int n) {
        return _mm256_min_epi32(_mm256_set1_epi32(n),_mm256_max_epi32(_mm256_set1_epi32(-n),v));
      };
      auto x0=_mm256_mullo_epi32(load(features.data()+2),_mm256_set1_epi32(err));
      auto step=_mm256_srli_epi32(_mm256_add_epi32(_mm256_abs_epi32(x0),_mm256_set1_epi32(32768)),16);
      auto d=clip(_mm256_sign_epi32(step,x0),48);
      int* v=shared[b].data()+2;
      int* w=contexts[group].data()+2;
      _mm256_storeu_si256((__m256i*)v,clip(_mm256_add_epi32(load(v),d),2048));
      _mm256_storeu_si256((__m256i*)w,clip(_mm256_add_epi32(load(w),_mm256_slli_epi32(d,1)),3072));
    }
    for (int j=0;j<(vectorMix?2:K);++j) {
      int d=clampi(rnd(features[j]*err,65536),-48,48);
      int& v=shared[b][j];
      v=clampi(v+d,-2048,2048);
      int& w=contexts[group][j];
      w=clampi(w+2*d,-3072,3072);
    }
    for (int j=0;j<8;++j) counts[32768*j+keys[j]].add(x);
    local[c]=local[c]*2+x;
    history=history*2+x;prev=c;last=b;
  }
};
