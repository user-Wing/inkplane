// The ICR1 envelope carries a fitted residual predictor around a complete IC3S.
// The four activity classes, clamped taps and Q7 rounding are decoder syntax.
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
static FilterTable fitFilter(const V& raw, const uint8_t* source, int w, int h) {
  FilterTable table{};
  size_t offset=0;
  for (int plane=0; plane<3; ++plane) {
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

static V applyFilter(const V& raw, int w, int h, const FilterTable& table) {
  V out(raw.size());
  size_t offset=0;
  for (int plane=0; plane<3; ++plane) {
    const int cols=plane ? (w+1)/2 : w, rows=plane ? (h+1)/2 : h;
    for (int y=0; y<rows; ++y) {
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
    offset+=size_t(2)*cols*rows;
  }
  return out;
}

static V filterStream(const V& inner, const FilterTable& table) {
  V out{'I','C','R','1'};
  putLE(out,uint32_t(inner.size()+filterBytes),4);
  putLE(out,0,4);
  for (const auto& plane:table) for (const auto& row:plane)
    for (int value:row) putLE(out,uint16_t(value),2);
  append(out,inner);
  const uint32_t crc=crc32(out,12);
  for (int i=0; i<4; ++i) out[8+i]=uint8_t(crc>>(8*i));
  return out;
}

static V readFiltered(const V& stream, FilterTable& table) {
  ck(stream.size()>=12+filterBytes+envelope && getLE(stream,4,4)==stream.size()-12 &&
     getLE(stream,8,4)==crc32(stream,12));
  size_t pos=12;
  for (auto& plane:table) for (auto& row:plane) for (int& value:row) {
    int u=int(getLE(stream,pos,2)); pos+=2;
    value=u>=32768 ? u-65536 : u;
    ck(abs(value)<=255);
  }
  return V(stream.begin()+pos,stream.end());
}
