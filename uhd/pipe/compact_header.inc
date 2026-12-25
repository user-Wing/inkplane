// ICR5 packs canonical P1/P2 headers. ICR8/9 also carry the mesh type;
// ICR9 signals both chroma quantizers explicitly.
// 12-byte outer envelope, 16-bit arithmetic header length, header, then
// unchanged tile payloads without their four deterministic flushing bytes.
static bool isCompactHeader(const V& data) {
  return data.size()>=4 && (!memcmp(data.data(),"ICR5",4) || !memcmp(data.data(),"ICR8",4) || !memcmp(data.data(),"ICR9",4) || (!memcmp(data.data(),"ICR",3) && ((data[3]>='E' && data[3]<='H') || data[3]=='T' || data[3]=='J' || data[3]=='K' || data[3]>='L' && data[3]<='R')));
}

struct HeaderCoder {
  AC io;
  int counts[20][2]{};
  int relative=0;
  int literal(int n,int v=0) {
    int x=0;
    for (int i=n-1;i>=0;--i) x=2*x+io.bitCore(0,(v>>i)&1,2048);
    return x;
  }
  int bit(int ctx,int v) {
    auto& c=counts[ctx];
    const int p=clamp((2*c[0]+1)*2048/(c[0]+c[1]+1),1,4095);
    const int x=io.bitCore(0,v,p);
    ++c[x];
    return x;
  }
  static int width(int x) {
    int n=0;
    for (x=abs(x);x;x>>=1) ++n;
    return n;
  }
  // Clipped taps often match their corresponding unbounded tap. Adjacent
  // interpolated pairs are also correlated. Only use earlier entries.
  template<size_t K>
  void row(array<int,K>& a) {
    auto predict=[&](int i) {
      if (K==16 && i>=4 && i<12) return a[i%4];
      if (K==20 && i>=10 && i<16) return a[(i-10)%4];
      if (K==20 && (i==17 || i==19)) return a[i-1];
      return 0;
    };
    int delta=0;
    for (int i=0;i<int(K);++i) delta+=width(a[i]-predict(i))-width(a[i]);
    const bool use=K>8 && bit(8,delta<0);
    int n=0;
    for (int i=0;i<int(K);++i) n=max(n,width(a[i]-(use?predict(i):0)));
    const int high=n>7;
    n=literal(3,min(n,7));
    if (n==7) n+=bit(9,high);
    for (int i=0;i<int(K);++i) {
      const int base=use?predict(i):0,v=a[i]-base;
      int x=0;
      for (int j=n-1;j>=0;--j) {
        const int b=(abs(v)>>j)&1;
        x=2*x+(x?literal(1,b):bit(min(5,relative?n-1-j:j),b));
      }
      a[i]=base+(x && literal(1,v<0)?-x:x);
      ck(abs(a[i])<=(K==8?255:127));
    }
  }
  void phase(V& data) {
    for (int i=0;i<phaseGuardBytes;++i) {
      const int x=io.enc?data.at(i):0;
      ck(x<=10);
      int y=0;
      if (bit(6+(i%phaseGuardClasses>=32),x!=0)) {
        y=1;
        while (y<10 && bit(9+y,x>y)) ++y;
      }
      if (!io.enc) data.push_back(uint8_t(y));
    }
  }
};

static V compactPacket(const V& src,bool enc,int relative=0,const array<V,3>* replace=nullptr,bool quick=false,vector<uint8_t>* tileMix=nullptr) {
  if (!enc) quick=src.size()>=4 && (src[3]=='J' || src[3]=='K' || src[3]=='T');
  V coded,tiles;
  size_t offset=0;
  if (!enc) {
    ck(isCompactHeader(src) && src.size()>=14 && src.size()-12==getLE(src,4,4) &&
       crc32(src,12)==getLE(src,8,4));
    const size_t n=getLE(src,12,2);
    ck(n && n<=1024 && n<=src.size()-14);
    offset=14+n;
    coded.assign(src.begin()+14,src.begin()+offset);
    coded.resize(n+4);
  }
  HeaderCoder h{AC(enc,std::move(coded),1)};
  h.relative=h.literal(1,relative);
  const int kind=h.literal(2,enc?src[3]-'1':0);
  ck(kind!=1);
  FilterTable table{};
  PatchFilter bank;
  bank.cross=kind==3;
  auto* patch=kind?&bank:nullptr;
  V inner,control,frame;
  if (enc) {
    inner=readFiltered(src,table,patch);
    ck(inner.size()>=16 && !memcmp(inner.data(),"IXR",3) && (inner[3]=='1' || inner[3]=='L' || inner[3]=='7' || inner[3]=='8' || inner[3]=='9'));
    frame=unpackSeams(V(inner.begin()+8,inner.end()),control);
    ck(frame.size()>=envelope && !memcmp(frame.data(),"IC3S",4));
  }
  if (patch) for (auto& a:bank.coeff) h.row(a);
  if (bank.cross) {
    for (auto& f:bank.cc) for (auto& a:f.coeff) h.row(a);
  } else for (int p=kind?1:0;p<3;++p) for (auto& a:table[p]) h.row(a);
  const bool lean=enc ? inner[3]=='L' : src[3]=='L' || src[3]=='R';
  const bool mesh=!lean && (enc ? inner[3]!='1' : !quick && src[3]!='5' && src[3]!='Q');
  const bool field=enc ? inner[3]=='9' : mesh && src[3]>='E';
  V prefix{'I','X','R',uint8_t(lean ? 'L' : field ? '9' : mesh ? '7'+h.literal(1,enc && inner[3]=='8') : '1')};
  const int layout=h.literal(8,enc?frame[4]:0);
  const bool tiled=!(layout&1);
  const uint32_t common=uint32_t(58929|X_MACRO|X_LONG64|X_RECT_WIDE|X_TILE|X_DEBLOCK|
                                 X_WIENER|(tiled?0:X_SEAM_LAST));
  const int preset=h.literal(1,enc && getLE(inner,4,4)==common && frame[6]==0x43 && frame[7]==0x53);
  if (preset) putLE(prefix,common,4);
  else for (int i=4;i<8;++i) prefix.push_back(uint8_t(h.literal(8,enc?inner[i]:0)));
  const int f=preset?0x43:h.literal(8,enc?frame[6]:0),g=preset?0x53:h.literal(8,enc?frame[7]:0);
  const int w=h.literal(16,enc?getLE(frame,8,2):0),height=h.literal(16,enc?getLE(frame,10,2):0);
  pictureSize(w,height);
  // ICRJ signals both tile grids, explicit chroma Q and level-3 finish.
  if (quick) ck(tiled && !mesh);
  const int grid=quick ? 2+h.literal(2,enc?frame.at(envelope)-2:0) : tiled?4:1;
  const int uv=quick ? 2+h.literal(2,enc?frame.at(envelope+getLE(frame,12,4)+4)-2:0) : tiled?3:1;
  ck(grid<=4 && uv<=4);
  int chromaQ[3]{};
  if (quick) for (int p=1;p<=2;++p) {
    int v=enc ? int(getLE(frame,envelope+getLE(frame,12,4)+(p==2?getLE(frame,16,4):0)+5,2)) : 1;
    chromaQ[p]=1+h.literal(9,v-1);
  }
  if (tiled) {
    const int n=h.literal(16,int(control.size()));
    ck(n>0);
    if (enc) append(tiles,control);
    else {
      ck(size_t(n)<=src.size()-offset);
      control.assign(src.begin()+offset,src.begin()+offset+n);
      offset+=n;
    }
  } else h.phase(control);

  auto jobs=enc?unpackFrame(frame,w,height):jobsFor(w,height,grid,grid,uv);
  ck(jobs.size()==size_t(grid*grid+2*uv*uv));
  const int q=1+h.literal(9,enc?int(getLE(jobs[0].bitstream,13,2))-1:0);
  bool overrideUV=false;
  if (mesh) {
    ck(!tiled);
    overrideUV=field ? true : enc ? (getLE(jobs[1].bitstream,13,2)!=uint32_t(quantizer(q,1,true)) ||
                      getLE(jobs[2].bitstream,13,2)!=uint32_t(quantizer(q,2,true))) : src[3]=='9';
  }
  int bits=0;
  if (enc) for (const auto& j:jobs) bits=max(bits,HeaderCoder::width(int(j.bitstream.size())));
  if (replace) {
    ck(enc && !tiled && (field || !mesh));
    for (auto& a:*replace) {
      ck(a.size()>=4 && getLE(a,a.size()-4,4)==0);
      bits=max(bits,HeaderCoder::width(int(a.size())));
    }
  }
  bits=h.literal(5,bits);
  ck(bits>0 && bits<=30);
  if (tileMix) {
    ck(quick && tiled);
    if (!enc) tileMix->resize(jobs.size());
    ck(tileMix->size()==jobs.size());
  }
  for (auto& j:jobs) {
    if (tileMix) {
      auto& bit=tileMix->at(&j-jobs.data());
      bit=uint8_t(h.literal(1,bit));
    }
    auto& b=j.bitstream;
    const bool compact=tiled && j.component;
    const int qp=quick && j.component ? chromaQ[j.component] : overrideUV && j.component ? 1+h.literal(9,enc?int(getLE(b,13,2))-1:0) : quantizer(q,j.component,true);
    const int skip=compact?0:j.component?HDR_V3:HDR_V5;
    if (enc) ck(b.size()>=size_t(skip+4) && getLE(b,b.size()-4,4)==0);
    const V* sub=replace ? &(*replace)[j.component] : nullptr;
    const size_t n=h.literal(bits,enc?int(sub?sub->size():b.size()-skip)-4:0);
    if (sub) tiles.insert(tiles.end(),sub->begin(),sub->end()-4);
    else if (enc) tiles.insert(tiles.end(),b.begin()+skip,b.end()-4);
    else {
      ck(n<=src.size()-offset);
      if (compact) j.compactQ=qp;
      else {
        // Quick containers signal a profile-6 / version-16 luma header through
        // the `relative` header bit, which is otherwise always 0 for quick
        // streams. Old quick packets reconstruct profile 5 / version 15.
        const bool eefLuma = quick && h.relative;
        b={'I','P','C','1',uint8_t(j.component?3:eefLuma?16:15),10};
        putLE(b,flags,2);putLE(b,qm,1);
        putLE(b,j.rect.w,2);putLE(b,j.rect.h,2);
        putLE(b,qp,2);putLE(b,uint32_t(n)+4,4);
        putLE(b,0,4);putLE(b,0,4);putLE(b,tools,1);
        if (!j.component) putLE(b,uint8_t(eefLuma?6:5),1);
      }
      b.insert(b.end(),src.begin()+offset,src.begin()+offset+n);
      offset+=n;
      putLE(b,0,4);
      if (!compact) {
        const auto crc=taggedCrc(b);
        for (int i=0;i<4;++i) b[CRC_OFFSET+i]=uint8_t(crc>>(8*i));
      }
    }
  }
  if (enc) {
    h.io.flushEnc();
    auto& data=h.io.b;
    data.resize(data.size()-4);
    ck(data.size()<=1024);
    V out{'I','C','R',uint8_t(tileMix?'T':quick?'J':lean?'L':field?'E':overrideUV?'9':mesh?'8':'5')};
    putLE(out,uint32_t(2+data.size()+tiles.size()),4);putLE(out,0,4);
    putLE(out,uint32_t(data.size()),2);append(out,data);append(out,tiles);
    const auto crc=crc32(out,12);
    for (int i=0;i<4;++i) out[8+i]=uint8_t(crc>>(8*i));
    return out;
  }
  // The encoder emits two termination bits after the renormalisation bits.
  const size_t used=h.io.pos-32+2;
  ck((used+7)/8==h.io.b.size()-4 && offset==src.size());
  if (used%8) ck(!(h.io.b[used/8] & ((1<<(8-used%8))-1)));
  frame=packFrame(w,height,grid,grid,jobs,f>>6,(f>>4)&1,(f>>5)&1,(g>>4)&1,(g>>5)&1,(g>>6)&1,
                  g>>7,(f>>3)&1,(g>>1)&3,(f>>1)&3,(g>>3)&1,((layout-1)>>1)&1,
                  ((layout-1)>>2)&3,((layout-1)>>4)&3,((layout-1)>>6)&1,(layout-1)>>7,uv);
  append(prefix,packSeams(frame,control,tiled?1:12));
  return filterStream(prefix,table,patch);
}

static V compactHeader(const V& src) {
  if (src.size()<4 || memcmp(src.data(),"ICR",3) || (src[3]!='1' && src[3]!='3' && src[3]!='4')) return src;
  const size_t end=12+(src[3]=='1'?filterBytes:PatchFilter::classes*PatchFilter::K+2*filterBytes/3);
  if (src.size()<end+16 || memcmp(src.data()+end,"IXR",3) ||
      (memcmp(src.data()+end+8,"ISFC",4) && memcmp(src.data()+end+8,"ISF1",4))) return src;
  try {
    auto a=compactPacket(src,true,0),b=compactPacket(src,true,1);
    const auto& best=a.size()<=b.size()?a:b;
    if (best.size()<src.size() && compactPacket(best,false)==src) return best;
  } catch (const runtime_error&) {} catch (const out_of_range&) {}
  return src;
}
