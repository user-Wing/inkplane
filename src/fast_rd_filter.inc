// The ICR1 envelope carries a fitted residual predictor around a complete IC3S.
// The four activity classes, clamped taps and Q7 rounding are decoder syntax.
template<class Work>
static void restoreRows(int count,int workers,Work work) {
  const int n=min({count,workers,8});
  if (n<=1) { work(0,count); return; }
  vector<future<void>> tasks;
  for (int j=1;j<n;++j)
    tasks.push_back(async(launch::async,[&,j]{work(count*j/n,count*(j+1)/n);}));
  work(0,count/n);
  for (auto& t:tasks) t.get();
}

using FilterTable = std::array<std::array<std::array<int,8>,4>,3>;
constexpr size_t filterBytes = 3*4*8*2;

static int readSample(const uint8_t* row, int x) {
  return row[2*x] | int(row[2*x+1])<<8;
}

struct FilterRow {
  const uint8_t *a,*b,*c,*d,*e;
  int width;
  FilterRow(const uint8_t* raw, int w, int h, int y) : width(w) {
    const auto row=[&](int j){ return raw+2*size_t(std::clamp(j,0,h-1))*w; };
    a=row(y-2); b=row(y-1); c=row(y); d=row(y+1); e=row(y+2);
  }
  int taps(int x, int* f) const {
    const int xm=std::max(x-1,0),xp=std::min(x+1,width-1),p=readSample(c,x);
    const int l=readSample(c,xm)-p,r=readSample(c,xp)-p,t=readSample(b,x)-p,s=readSample(d,x)-p;
    const int tl=readSample(b,xm)-p,tr=readSample(b,xp)-p,bl=readSample(d,xm)-p,br=readSample(d,xp)-p;
    const auto clip=[](int v){return std::clamp(v,-24,24);};
    f[0]=l+r; f[1]=t+s; f[2]=tl+tr+bl+br;
    f[3]=readSample(c,std::max(x-2,0))+readSample(c,std::min(x+2,width-1))-2*p;
    f[4]=readSample(a,x)+readSample(e,x)-2*p;
    f[5]=clip(l)+clip(r); f[6]=clip(t)+clip(s); f[7]=clip(tl)+clip(tr)+clip(bl)+clip(br);
    const int activity=abs(l)+abs(r)+abs(t)+abs(s);
    return int(activity>48)+int(activity>192)+int(activity>448);
  }
};

template<int stride=7>
static FilterTable fitFilter(const V& raw, const uint8_t* source, int w, int h, int weight=0, bool chromaOnly=false) {
  FilterTable table{};
  size_t offset=chromaOnly ? size_t(2)*w*h : 0;
  for (int plane=int(chromaOnly); plane<3; ++plane) {
    const int cols=plane ? (w+1)/2 : w, rows=plane ? (h+1)/2 : h;
    int64_t sums[4][8][9]{};
    int counts[4]{};
    for (int y=0; y<rows; ++y) {
      const FilterRow row(raw.data()+offset,cols,rows,y);
      const auto* ref=source+offset+size_t(2)*cols*y;
      for (int x=(stride-(size_t(y)*cols)%stride)%stride; x<cols; x+=stride) {
        int f[8];
        int k=row.taps(x,f);
        const int err=readSample(ref,x)-readSample(row.c,x);
        ++counts[k];
        for (int i=0; i<8; ++i) {
          for (int j=i; j<8; ++j) sums[k][i][j]+=f[i]*f[j];
          sums[k][i][8]+=f[i]*err;
        }
        if (weight && !plane && x>0 && x+1<cols && y>0 && y+1<rows) {
          // Gradient residual to a crossed contour. Compare taps only within
          // the same coefficient class; keep ordinary SSE as the anchor.
          for (int axis=0;axis<2;++axis) {
            int z[8]; const int xx=x-int(!axis), yy=y-int(axis);
            const FilterRow other(raw.data()+offset,cols,rows,yy);
            if (other.taps(xx,z)!=k) continue;
            const int prev=readSample(source+offset+size_t(2)*cols*yy,xx);
            const int grad=readSample(ref,x)-prev;
            if (abs(grad)<48) continue;
            const int errGrad=err-(prev-readSample(other.c,xx));
            for (int i=0;i<8;++i) z[i]=f[i]-z[i];
            for (int i=0;i<8;++i) {
              for (int j=i;j<8;++j) sums[k][i][j]+=I(weight)*z[i]*z[j]/32;
              sums[k][i][8]+=I(weight)*z[i]*errGrad/32;
            }
          }
        }
      }
    }
    for (int k=0; k<4; ++k) {
      if (counts[k]<32) continue;
      double a[8][9]{},trace=0;
      for (int i=0; i<8; ++i) {
        trace+=sums[k][i][i];
        for (int j=i; j<8; ++j) a[i][j]=a[j][i]=double(sums[k][i][j]);
        a[i][8]=double(sums[k][i][8]);
      }
      // The ridge makes the normal matrix positive definite, including flat tiles.
      for (int i=0; i<8; ++i) a[i][i]+=std::max(64.,trace*.0001);
      for (int i=0; i<8; ++i) {
        const double pivot=a[i][i];
        for (int j=i+1; j<=8; ++j) a[i][j]/=pivot;
        for (int t=i+1; t<8; ++t)
          for (int j=i+1; j<=8; ++j) a[t][j]-=a[t][i]*a[i][j];
      }
      for (int i=7; i>=0; --i) {
        for (int j=i+1; j<8; ++j) a[i][8]-=a[i][j]*a[j][8];
        table[plane][k][i]=std::clamp(int(std::nearbyint(a[i][8]*128)),-255,255);
      }
    }
    offset+=size_t(2)*cols*rows;
  }
  return table;
}

static V applyFilter(const V& raw, int w, int h, const FilterTable& table,int workers=1,int firstPlane=0) {
  V out(raw.size());
  size_t offset=firstPlane ? size_t(2)*w*h : 0;
  for (int plane=firstPlane; plane<3; ++plane) {
    const int cols=plane ? (w+1)/2 : w, rows=plane ? (h+1)/2 : h;
    restoreRows(rows,workers,[&](int first,int last) {
    for (int y=first; y<last; ++y) {
      const FilterRow row(raw.data()+offset,cols,rows,y);
      auto* dst=out.data()+offset+size_t(2)*cols*y;
      for (int x=0; x<cols; ++x) {
        int f[8],dot=0;
        const auto& coef=table[plane][row.taps(x,f)];
        for (int j=0; j<8; ++j) dot+=coef[j]*f[j];
        const int z=std::clamp(readSample(row.c,x)+((dot+64)>>7),0,1023);
        dst[2*x]=uint8_t(z); dst[2*x+1]=uint8_t(z>>8);
      }
    }
    });
    offset+=size_t(2)*cols*rows;
  }
  return out;
}

#include "patch_filter.inc"

static_assert(2*ChromaFilter::classes*ChromaFilter::K==2*filterBytes/3);
static V filterStream(const V& inner,const FilterTable& table,const PatchFilter* patch=nullptr) {
  V out{'I','C','R',uint8_t(patch?(patch->cross?'4':'3'):'1')};
  const int bytes=patch ? PatchFilter::classes*PatchFilter::K+2*filterBytes/3 : filterBytes;
  putLE(out,uint32_t(inner.size()+bytes),4);
  putLE(out,0,4);
  if (patch) for (const auto& row:patch->coeff)
    for (int v:row) out.push_back(uint8_t(v));
  if (patch && patch->cross) {
    for (const auto& f:patch->cc) for (const auto& row:f.coeff)
      for (int v:row) out.push_back(uint8_t(v));
  } else for (int c=patch?1:0;c<3;++c) for (const auto& row:table[c])
    for (int value:row) putLE(out,uint16_t(value),2);
  append(out,inner);
  const uint32_t crc=crc32(out,12);
  for (int i=0;i<4;++i) out[8+i]=uint8_t(crc>>(8*i));
  return out;
}

static V readFiltered(const V& stream,FilterTable& table,PatchFilter* patch,size_t minPayload=envelope) {
  const int bytes=patch ? PatchFilter::classes*PatchFilter::K+2*filterBytes/3 : filterBytes;
  ck(stream.size()>=12+bytes+minPayload && getLE(stream,4,4)==stream.size()-12 &&
     getLE(stream,8,4)==crc32(stream,12));
  size_t pos=12;
  if (patch) for (auto& row:patch->coeff) for (int& v:row) {
    const int a=stream[pos++]; v=a<128 ? a : a-256;
  }
  if (patch && patch->cross) {
    for (auto& f:patch->cc) for (auto& row:f.coeff) for (int& v:row) {
      const int a=stream[pos++]; v=a<128 ? a : a-256;
    }
  } else for (int c=patch?1:0;c<3;++c) for (auto& row:table[c]) for (int& value:row) {
    int u=int(getLE(stream,pos,2)); pos+=2;
    value=u>=32768 ? u-65536 : u;
    ck(abs(value)<=255);
  }
  return V(stream.begin()+pos,stream.end());
}
