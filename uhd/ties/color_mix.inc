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
      int p=(a.z*4096+pr*3)/(a.n+3);
      features[j+2]=o.stretch[clampi(p,1,4095)]-base;
    }
    int sum=base*4096;
    for (int j=0;j<K;++j) sum+=features[j]*(shared[b][j]+contexts[group][j]);
    return clampi(o.squash[clampi(2048+rnd(sum,4096),0,4096)],1,4095);
  }
  void update(unsigned c,int b,int pr,int x,const array<unsigned,8>& keys) {
    const int err=(x?0:4096)-pr;
    for (int j=0;j<K;++j) {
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
