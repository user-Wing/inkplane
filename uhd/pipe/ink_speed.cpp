#include "image_front.h"
#include <zlib.h>
#include <atomic>
#include <future>
#include "lane_pool.hpp"
#include <iomanip>
#include <memory>
#include <sstream>

#include "pipe.hpp"
extern const signed char* priorModel();
extern unsigned char* mapR5(const char* name,size_t bytes);
extern void unmapR5(unsigned char* data);
#define main ipc1_plane_main
#include "ipc1.cpp"
#undef main

namespace {

struct Rect {
  int x, y, w, h;
};

struct Job {
  Rect rect;
  int component;
  V bitstream;
  vector<uint8_t> edges;
  int edgeW=0,compactQ=0;
};

constexpr int envelope = 28;
// Single Y, joint CfL and fixed-count CDF. With step field 3 the two
// CDF bits select an entropy variant. Mode 29 maps to the zero pattern.
constexpr int p1Fixed=1+128+4, p1Cascade=p1Fixed+3*16;
constexpr int p1Projected=p1Cascade+4, p1Boundary=p1Cascade+8, p1Ranked=p1Cascade-4;
constexpr int p2Ranked=p1Ranked+1;
// Layouts 179/180 are reserved step=3 variants. Bit 1 here identifies
// the sign context and does not select a different macro transform.
constexpr int p1Contour=p1Ranked+2, p2Contour=p2Ranked+2;
constexpr int p1Template=p1Contour+4, p2Template=p2Contour+4;
constexpr int p1Motif=p1Template+4, p2Motif=p2Template+4;
constexpr int p1Sparse=191, p2Sparse=192;
// Reserved step=3 layouts. Both imply joint CfL and the count-based
// continuation model. No external predictor or initial counts are needed.
constexpr int p1Context=61, p2Context=62, p1JointTemplate=57, p1MotionTemplate=53, p1Gradient=49, p1Phase=51, p1Color=55;
constexpr int flags = 31493, qm = 2, tools = 111;

int cells(int n) { return (n + 63) / 64; }

vector<Job> jobsFor(int w, int h, int nx, int ny,int uvGrid=1) {
  ck(nx >= 1 && nx <= min(4, cells(w)) && ny >= 1 && ny <= min(4, cells(h)));
  auto cut = [](int full, int i, int n) { return min(full, 64 * (cells(full) * i / n)); };
  vector<Job> jobs;
  for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
    int x = cut(w, i, nx), y = cut(h, j, ny);
    jobs.push_back({{x, y, cut(w, i + 1, nx) - x, cut(h, j + 1, ny) - y}, 0, {}});
  }
  const int cw=(w+1)/2,ch=(h+1)/2;
  ck(uvGrid>=1 && uvGrid<=min({4,cells(cw),cells(ch)}));
  for (int component:{1,2}) for (int j=0;j<uvGrid;++j) for (int i=0;i<uvGrid;++i) {
    const int x=cut(cw,i,uvGrid),y=cut(ch,j,uvGrid);
    jobs.push_back({{x,y,cut(cw,i+1,uvGrid)-x,cut(ch,j+1,uvGrid)-y},component,{}});
  }
  return jobs;
}

template<class Work>
void runJobs(vector<Job>& jobs, int n, Work work, int first=0, int count=-1) {
  const bool whole=count<0;
  if (whole) count=int(jobs.size());
  atomic<size_t> next{0};
  auto worker = [&] {
    for (size_t k; (k = next.fetch_add(1, memory_order_relaxed)) < size_t(count);)
      // Start both whole chroma planes early. The wire stays in tile order.
      work(jobs[whole ? (k+jobs.size()-2)%jobs.size() : first+k]);
  };
  vector<Pending<void>> pool;
  for (int i = 1; i < min(n,count); ++i) pool.push_back(schedule(worker));
  worker();
  for (auto& item : pool) item.get();
}

size_t pictureSize(int w, int h, I maxPixels=50000000) {
  ck(w > 0 && h > 0 && w <= 65535 && h <= 65535 && I(w) * h <= maxPixels);
  return 2 * (size_t(w) * h + 2 * size_t((w + 1) / 2) * ((h + 1) / 2));
}

size_t sourcePos(int w, int h, const Job& job, int row) {
  if (job.component == 0) return 2 * (size_t(job.rect.y + row) * w + job.rect.x);
  const size_t cw = (w + 1) / 2, ch = (h + 1) / 2;
  return 2 * (size_t(w)*h + cw*(ch*(job.component-1)+job.rect.y+row)+job.rect.x);
}

V getPlane(const V& src, int w, int h, const Job& job) {
  const auto& r = job.rect;
  V pixels(2 * size_t(r.w) * r.h);
  for (int j = 0; j < r.h; ++j)
    memcpy(pixels.data() + 2 * size_t(j) * r.w, src.data() + sourcePos(w, h, job, j), 2 * r.w);
  return pixels;
}

void putPlane(V& dst, int w, int h, const Job& job, const V& pixels) {
  const auto& r = job.rect;
  for (int j = 0; j < r.h; ++j)
    memcpy(dst.data() + sourcePos(w, h, job, j), pixels.data() + 2 * size_t(j) * r.w, 2 * r.w);
}

void append(V& out, const V& src) { out.insert(out.end(), src.begin(), src.end()); }

static vector<uint16_t> cropGuide(const vector<uint16_t>& plane,int stride,const Rect& r) {
  vector<uint16_t> out(size_t(r.w)*r.h);
  for (int y=0;y<r.h;++y)
    copy_n(plane.data()+size_t(r.y+y)*stride+r.x,r.w,out.data()+size_t(y)*r.w);
  return out;
}

V packFrame(int w, int h, int nx, int ny, const vector<Job>& jobs,int rich=0,int detail=0,int wideKernel=0,int cross=0,int linked=0,int carry=0,int profile=0,int qweight=0,int spectral=0,int extraAC=0,int sampled=0,int lowWide=0,int cdfMode=0,int stepMode=0,int warpLuma=0,int jointCfL=0,int uvGrid=1,bool lift=false,int signMode=0) {
  const int n = nx * ny;
  V y;
  if (n > 1) {
    y = {uint8_t(nx), uint8_t(ny)};
    for (int i = 0; i < n; ++i) putLE(y, uint32_t(jobs[i].bitstream.size()), 4);
  }
  for (int i = 0; i < n; ++i) append(y, jobs[i].bitstream);
  V chroma[2];
  const int nc=uvGrid*uvGrid;
  for (int plane=0;plane<2;++plane) {
    auto& p=chroma[plane];
    const int first=n+plane*nc;
    if (nc>1) {
      const int q=jobs[first].compactQ;
      p={'I','C','T',uint8_t(q?'2':'1'),uint8_t(uvGrid)};
      if (q) putLE(p,uint32_t(q),2);
      for (int t=0;t<nc;++t) {
        ck(jobs[first+t].compactQ==q);
        putLE(p,uint32_t(jobs[first+t].bitstream.size()),4);
      }
    }
    for (int t=0;t<nc;++t) append(p,jobs[first+t].bitstream);
  }
  V out{'I','C','3','S',uint8_t((n == 1 ? 1 : 2)+2*lowWide+4*cdfMode+16*stepMode+64*warpLuma+128*jointCfL),10,uint8_t(1|(rich<<6)|(extraAC<<1)|(qweight<<3)|(detail<<4)|(wideKernel<<5)),uint8_t(1|(cross<<4)|(linked<<5)|(carry<<6)|(profile<<7)|(spectral<<1)|(sampled<<3))};
  if (signMode==1) out[4]=uint8_t(n==1 ? p1Contour : p2Contour);
  if (signMode==2) out[4]=uint8_t(n==1 ? p1Template : p2Template);
  if (signMode==3) out[4]=uint8_t(n==1 ? p1Motif : p2Motif);
  if (signMode==10) { ck(n==1);out[4]=p1Color; }
  if (signMode==9) { ck(n==1);out[4]=p1Phase; }
  if (signMode==8) { ck(n==1);out[4]=p1Gradient; }
  if (signMode==7) { ck(n==1);out[4]=p1MotionTemplate; }
  if (signMode==6) { ck(n==1);out[4]=p1JointTemplate; }
  if (signMode==5) out[4]=uint8_t(n==1 ? p1Context : p2Context);
  if (signMode==4) out[4]=uint8_t(n==1 ? p1Sparse : p2Sparse);
  if (lift) out[3]='L';
  putLE(out, w, 2); putLE(out, h, 2);
  for (size_t size : {y.size(), chroma[0].size(), chroma[1].size()})
    putLE(out, uint32_t(size), 4);
  putLE(out, 0, 4);
  append(out, y);
  append(out,chroma[0]);
  append(out,chroma[1]);
  uint32_t crc = ~crc32part(crc32part(~0u, out, 0, 24), out, envelope, out.size());
  for (int k = 0; k < 4; ++k) out[24 + k] = uint8_t(crc >> (8 * k));
  return out;
}

vector<Job> unpackFrame(const V& in, int w, int h) {
  ck(in.size() >= envelope && (!memcmp(in.data(), "IC3S", 4) || !memcmp(in.data(), "IC3L", 4)));
  const bool knownLayout = in[4]>=1 && in[4]<=240 && ((in[4]-1)&63)<48;
  ck((knownLayout || in[4]==p1Color || in[4]==p1Phase || in[4]==p1Gradient || in[4]==p1MotionTemplate || in[4]==p1JointTemplate || in[4]==p1Cascade || in[4]==p1Projected || in[4]==p1Boundary || in[4]==p1Ranked || in[4]==p2Ranked || in[4]==p1Contour || in[4]==p2Contour || in[4]==p1Template || in[4]==p2Template || in[4]==p1Motif || in[4]==p2Motif || in[4]==p1Sparse || in[4]==p2Sparse || in[4]==p1Context || in[4]==p2Context) && in[5] == 10 && (in[6]&1)==1 && (in[7]&1)==1);
  const size_t ny = getLE(in, 12, 4), nu = getLE(in, 16, 4), nv = getLE(in, 20, 4);
  ck(envelope + ny + nu + nv == in.size() && ny > 0 && nu > 0 && nv > 0);
  ck(~crc32part(crc32part(~0u, in, 0, 24), in, envelope, in.size()) == getLE(in, 24, 4));
  const bool tiled = !(in[4]&1);
  ck(!tiled || ny >= 2);
  const int nx = tiled ? in[envelope] : 1, nr = tiled ? in[envelope + 1] : 1;
  const size_t uStart=envelope+ny,vStart=uStart+nu;
  const auto version=[&](size_t start,size_t n) {
    return n>=5 && !memcmp(in.data()+start,"ICT",3) ? in[start+3]-'0' : 0;
  };
  const int uvVersion=version(uStart,nu);
  ck(uvVersion>=0 && uvVersion<=2 && uvVersion==version(vStart,nv));
  const int uvGrid=uvVersion ? in[uStart+4] : 1;
  ck(!uvVersion || (uvGrid>=2 && uvGrid==in[vStart+4]));
  auto jobs = jobsFor(w,h,nx,nr,uvGrid);
  const int n=nx*nr,nc=uvGrid*uvGrid;
  size_t offset = envelope + (tiled ? 2 + 4 * n : 0);
  ck(offset <= envelope + ny && (!tiled || n > 1));
  auto take = [&](Job& job, size_t size, size_t end) {
    ck(size > 0 && offset <= end && size <= end - offset);
    job.bitstream.assign(in.begin() + offset, in.begin() + offset + size);
    offset += size;
  };
  for (int i = 0; i < n; ++i)
    take(jobs[i], tiled ? getLE(in, envelope + 2 + 4 * i, 4) : ny, envelope + ny);
  ck(offset == envelope + ny);
  for (int plane=0;plane<2;++plane) {
    const size_t end=plane?in.size():vStart;
    const size_t sizes=offset+(uvVersion==2?7:5);
    if (nc>1) ck(sizes+4*nc<=end);
    const int q=uvVersion==2 ? getLE(in,offset+5,2) : 0;
    ck(uvVersion!=2 || (q>=1 && q<=512));
    if (nc>1) offset=sizes+4*nc;
    for (int t=0;t<nc;++t) {
      auto& j=jobs[n+plane*nc+t];
      take(j,nc>1?getLE(in,sizes+4*t,4):end-offset,end);
      ck(!q || j.bitstream.size()>=4);
      j.compactQ=q;
    }
    ck(offset==end);
  }
  return jobs;
}

int quantizer(int q, int component, bool finerChroma) {
  if (component == 1) return max(1, finerChroma ? (4 * q + 3) / 6 : (8 * q + 3) / 6);
  if (component == 2) return max(1, finerChroma ? (18 * q + 16) / 32 : (18 * q + 8) / 16);
  return q;
}

#include "fast_rd_filter.inc"
#include "oriented_restore.inc"
#include "restoration_unit.inc"
#include "deblock.inc"
#include "seam_guided.inc"
#include "seam_final.inc"
#include "seam_select.inc"
#include "grid_guard.inc"
#include "class_offset.inc"
#include "contour_guard.inc"
#include "compact_seam.inc"
#include "grid_long.inc"
#include "phase_guard.inc"
#include "contour_focus.inc"
#include "preset.inc"
#include "cfl.inc"
// IXR1 (8 bytes) is inside the normal ICR1 CRC and outside optional legacy
// ICF1. Syntax is determined from the packet, not the encoder environment.
static V packExperiment(V body,int flags,int mesh=0) {
  const uint32_t f=uint32_t(flags);
  V out{'I','X','R',uint8_t(mesh==4?'L':mesh?'6'+mesh:'1'),uint8_t(f),uint8_t(f>>8),uint8_t(f>>16),uint8_t(f>>24)};
  append(out,body);
  return out;
}
static vector<uint16_t> blockLuma420(const uint8_t* y,int w,int h) {
  const int cw=(w+1)/2,ch=(h+1)/2;
  vector<uint16_t> out(size_t(cw)*ch);
  auto pixel = [&](int x,int j) {const auto* p=y+2*(size_t(j)*w+x);return p[0]|(int(p[1])<<8);};
  for(int j=0;j<ch;++j) for(int i=0;i<cw;++i) {
    const int a=2*i,b=min(a+1,w-1),c=2*j,d=min(c+1,h-1);
    out[size_t(j)*cw+i]=uint16_t(2*(pixel(a,c)+pixel(b,c)+pixel(a,d)+pixel(b,d)));
  }
  return out;
}
#include "coarse_packet.inc"
#include "lifting_residual.inc"
static vector<uint16_t> blockChroma420(const uint8_t* raw,int w,int h) {
  const size_t offset=size_t(2)*w*h, n=size_t((w+1)/2)*((h+1)/2);
  vector<uint16_t> u(n);
  for (size_t i=0;i<n;++i) u[i]=uint16_t(readSample(raw+offset,int(i))*8);
  return u;
}
static vector<uint16_t> blockLuma420(const uint8_t* y,int w,int h,const Rect& r) {
  vector<uint16_t> out(size_t(r.w)*r.h);
  auto pixel = [&](int x,int j) {const auto* p=y+2*(size_t(j)*w+x);return p[0]|(int(p[1])<<8);};
  const bool simd=!Pic::envOn("INK_P2_SCALAR");
  for (int j=0;j<r.h;++j) {
    int i=0;
    // Sixteen Q3 box averages. 10-bit input fits in signed 16-bit lanes.
    const int row=2*(j+r.y);
    const auto* top=y+2*(size_t(row)*w+2*r.x);
    const auto* bottom=row+1<h ? top+2*w : top;
    for (;simd && i+16<=r.w && 2*(i+r.x+16)<=w;i+=16) {
      auto sum=[&](int k) {
        return _mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(top+4*k)),
                                _mm256_loadu_si256((const __m256i*)(bottom+4*k)));
      };
      auto v=_mm256_permute4x64_epi64(_mm256_hadd_epi16(sum(i),sum(i+8)),0xd8);
      _mm256_storeu_si256((__m256i*)&out[size_t(j)*r.w+i],_mm256_slli_epi16(v,1));
    }
    for(;i<r.w;++i) {
      const int a=2*(i+r.x),b=min(a+1,w-1),c=2*(j+r.y),d=min(c+1,h-1);
      out[size_t(j)*r.w+i]=uint16_t(2*(pixel(a,c)+pixel(b,c)+pixel(a,d)+pixel(b,d)));
    }
  }
  return out;
}
static vector<uint16_t> blockChroma420(const uint8_t* raw,int w,int h,const Rect& r) {
  const auto* plane=raw+size_t(2)*w*h;
  vector<uint16_t> u(size_t(r.w)*r.h);
  const bool simd=!Pic::envOn("INK_P2_SCALAR");
  for (int j=0;j<r.h;++j) {
    const auto* row=plane+2*(size_t(j+r.y)*((w+1)/2)+r.x);
    int i=0;
    if (simd) for (;i+16<=r.w;i+=16) {
      auto v=_mm256_loadu_si256((const __m256i*)(row+2*i));
      _mm256_storeu_si256((__m256i*)&u[size_t(j)*r.w+i],_mm256_slli_epi16(v,3));
    }
    for (;i<r.w;++i) u[size_t(j)*r.w+i]=uint16_t(readSample(row,i)*8);
  }
  return u;
}
// jobsFor gives U and V the same grid. Once U_i is committed, V_i can
// consume its own guide without waiting for any other U tile.
template<class Work>
static void runChromaPairs(vector<Job>& jobs,int workers,int nY,int nC,Work work) {
  runJobs(jobs,workers,[&](Job& u) {
    work(u);
    work(jobs[(&u-jobs.data())+nC]);
  },nY,nC);
}
#include "compact_header.inc"
#include "color_finish.inc"
#include "phase_tile.inc"
#include "encode.inc"

struct PostOnly { int wanted; int base=0; int mesh=0; V body; vector<Job> jobs; };
// Per-worker storage, indexed by tile rather than by OS thread.
struct R5Output {
  uint8_t* pixels;
  int coeff[16*20+2*4*8];
  vector<vector<int>> samples;
  vector<int16_t> delta;
};
V decodeFrame(const V& inputPacket, int workers, InkLayout& layout, V& icc, const char* audit=nullptr, int recode=0, V* recoded=nullptr, PostOnly* post=nullptr,int recodeRich=0,bool recodeCarry=false,int recodeSpectral=0,int recodeExtra=0,int recodeCDF=0,int recodeStep=0,array<V,3>* target=nullptr,R5Output* output=nullptr) {
  // IPE1 changes only the causal probability estimators. The trial
  // entropy model is never visible to the decoder.
  const int models=inputPacket.size()>14&&!memcmp(inputPacket.data(),"IPE1",4)?inputPacket[4]:0;
  V payload;
  if(models){
    ck(!recode&&!recoded&&!target&&!post&&models<=10&&(models&3)!=3);
    payload.assign(inputPacket.begin()+5,inputPacket.end());
  }
  const bool prefix=inputPacket.size()>=4 && !memcmp(inputPacket.data(),"IPW2",4);
  if (prefix) ck(inputPacket.size()>14 && (inputPacket[4]==1 || inputPacket[4]==6 || inputPacket[4]==8 || inputPacket[4]==9) && !recode && !recoded && !target && !post);
  const int swift=prefix?inputPacket[4]:0;
  if (swift) payload.assign(inputPacket.begin()+5,inputPacket.end());
  const V& original=models||swift?payload:inputPacket;
  const bool fx=original.size()>9&&!memcmp(original.data(),"IPF1",4);
  PhaseTile tile;
  const bool screenOn=original.size()>10&&!memcmp(original.data(),"IPP2",4);
  V bodyFx;
  if(screenOn){
    ck(!recode&&!recoded&&!target&&!post);
    tile.read(original,bodyFx);
  }
  if(fx){
    ck(original[4]<=8&&!memcmp(original.data()+5,"ICR",3)&&(original[8]=='T'||original[8]=='K'||original[8]=='J'));
    bodyFx.assign(original.begin()+5,original.end());
  }
  const V& packet=fx||screenOn?bodyFx:original;
  if (packet.size()>=4 && !memcmp(packet.data(),"ICL1",4)) return unpackLossless(packet,layout,icc);
  // ICRM..P carry the same finish modes as ICRE..H, with causal AC mixing.
  // ICRQ is the mixed form of single-tile ICR5.
  const bool adaptive=isCompactHeader(packet) && packet[3]=='T';
  if(models)ck(adaptive||(isCompactHeader(packet)&&packet[3]=='K'));
  const bool mixed=isCompactHeader(packet) && !adaptive && packet[3]>='M';
  vector<uint8_t> tileMix;
  V expanded;
  if (isCompactHeader(packet)) expanded=compactPacket(packet,false,0,nullptr,false,adaptive ? &tileMix : nullptr);
  const V& source=expanded.empty()?packet:expanded;
  FilterTable table{};
  PatchFilter bank;
  bank.cross=source.size()>=4 && !memcmp(source.data(),"ICR4",4);
  const bool patchY=source.size()>=4 && !memcmp(source.data(),"ICR3",4);
  auto* patch=(bank.cross || patchY) ? &bank : nullptr;
  const bool filtered=patch || (source.size()>=4 && !memcmp(source.data(),"ICR1",4));
  V inner;
  if (filtered) inner=readFiltered(source,table,patch);
  const V& wrapped=filtered ? inner : source;
  V experimental;
  int experiment=0;
  const int mesh=wrapped.size()>=8 && !memcmp(wrapped.data(),"IXR",3) && (wrapped[3]=='7' || wrapped[3]=='8' || wrapped[3]=='9') ? int(wrapped[3]-'6') : 0;
  const bool lean=wrapped.size()>=8 && !memcmp(wrapped.data(),"IXRL",4);
  if (lean || mesh || (wrapped.size()>=8 && !memcmp(wrapped.data(),"IXR1",4))) {
    const uint32_t f=getLE(wrapped,4,4);
    experiment=int(f&0x7fffffffu) | ((f&0x80000000u)?X_RECT_WIDE:0);
    ck(experiment!=0 && validNext(experiment) && (!(experiment & X_EXPLICIT) || (experiment & X_BLOCK)));
    experimental.assign(wrapped.begin()+8,wrapped.end());
  }
  ck(!patch || ((experiment & X_WIENER) && !(experiment & X_RU)));
  const V& wBody=experiment ? experimental : wrapped;
  RUInfo ru; V ruBody;
  if (experiment & X_RU) {
    ck(filtered && wBody.size()>=8 && !memcmp(wBody.data(),"IRU1",4));
    ruBody=readRU(wBody,ru);
  }
  const V& extendedBody=experiment & X_RU ? ruBody : wBody;
  V control,bodyBuf;
  const auto seamIs=[&](const char* magic) {return extendedBody.size()>=4 && !memcmp(extendedBody.data(),magic,4);};
  const bool contour=seamIs("ISF6") || seamIs("ISF7");
  const bool focus=seamIs("ISFF"),phaseFine=focus || seamIs("ISFE");
  const bool longGrid=seamIs("ISFA"),fine=phaseFine || longGrid || seamIs("ISFB");
  const bool compact=fine || seamIs("ISF8") || seamIs("ISF9");
  const bool offset=seamIs("ISF5") || seamIs("ISF7") || seamIs("ISF9");
  const bool phaseRing=seamIs("ISFD"), phase=phaseFine || phaseRing || seamIs("ISFC");
  const bool grid=phase || contour || offset || compact || seamIs("ISF4");
  const bool entropy=grid || (extendedBody.size()>=4 && !memcmp(extendedBody.data(),"ISF3",4));
  const bool select=entropy || (extendedBody.size()>=4 && !memcmp(extendedBody.data(),"ISF2",4));
  if (select || (extendedBody.size()>=4 && !memcmp(extendedBody.data(),"ISF1",4))) {
    ck((experiment & X_TILE) && (!select || (experiment & X_SEAM_LAST)));
    bodyBuf=unpackSeams(extendedBody,control);
  }
  const V& body=control.empty() ? extendedBody : bodyBuf;
  V gains,core;
  int cfl=0;
  V coarseWrap,afterCoarse;
  if (body.size()>=8 && !memcmp(body.data(),"IPG1",4)) {
    const size_t end=8+size_t(getLE(body,4,4));
    ck(end>11 && end<body.size() && (experiment & X_MACRO));
    coarseWrap.assign(body.begin(),body.begin()+end);
    afterCoarse.assign(body.begin()+end,body.end());
  }
  const V& coreBody=coarseWrap.empty()?body:afterCoarse;
  if (coreBody.size()>=4 && !memcmp(coreBody.data(),"ICF1",4)) core=unpackCfl(coreBody,gains,cfl);
  ck(coarseWrap.empty() || !cfl);
  ck(!(cfl && (experiment & X_BLOCK)));
  if (post) {
    constexpr int postFlags=X_TILE|X_DEBLOCK|X_WIENER|X_RU|X_MIX_BANK|X_SEAM_LAST;
    const int coreFlags=experiment & ~postFlags;
    ck(filtered && !cfl && (coreFlags & ~(X_MACRO|X_LONG64|X_RECT_WIDE|X_STX))==58929);
    post->base=coreFlags;post->mesh=lean?4:mesh;
  }
  if (recodeRich) ck((recodeRich>=1 && recodeRich<=3) && recoded && filtered && experiment && !cfl && !recode && !post && !(experiment & (X_DQ|X_TAIL)));
  ck(!recoded || recodeRich || (!experiment && recode && !(recode & ~(X_REPEAT | X_LINECODE))));
  const V& stream=cfl ? core : coreBody;
  ck(workers >= 1 && workers <= 32);
  ck(stream.size()>=envelope);
  const int w = int(getLE(stream, 8, 2)), h = int(getLE(stream, 10, 2));
  const size_t bytes=pictureSize(w,h);
  auto jobs = unpackFrame(stream, w, h);
  const bool lift=stream[3]=='L';
  ck(!lift || (experiment && !cfl && !recode));
  const int nY=int(count_if(jobs.begin(),jobs.end(),[](const Job& j){return !j.component;}));
  const int nC=(int(jobs.size())-nY)/2;
  // Preserve ICT2 sizes and Q. Y carries probabilities in tile order;
  // chroma starts fresh for each tile after its guide plane is available.
  const bool phaseColor=stream[4]==p1Color;
  const bool phaseTemplate=phaseColor || stream[4]==p1Phase;
  ck(!phaseColor || !recoded || recodeCDF>=14);
  const bool gradient=phaseTemplate || stream[4]==p1Gradient;
  ck(!phaseTemplate || !recoded || recodeCDF>=13);
  const bool motionTemplate=gradient || stream[4]==p1MotionTemplate;
  ck(!gradient || !recoded || recodeCDF>=12);
  const bool jointTemplate=motionTemplate || stream[4]==p1JointTemplate;
  ck(!jointTemplate || !recoded || recodeCDF>=(motionTemplate?11:10));
  ck(recodeCDF<10 || (nY==1 && nC==1));
  const bool continuation=jointTemplate || stream[4]==p1Context || stream[4]==p2Context;
  const bool sparse=continuation || stream[4]==p1Sparse || stream[4]==p2Sparse;
  const bool motif=sparse || stream[4]==p1Motif || stream[4]==p2Motif;
  const bool templateMRL=motif || stream[4]==p1Template || stream[4]==p2Template;
  const bool signTV=templateMRL || stream[4]==p1Contour || stream[4]==p2Contour;
  const bool tiledRank=stream[4]==p2Context || stream[4]==p2Sparse || stream[4]==p2Motif || stream[4]==p2Ranked || stream[4]==p2Contour || stream[4]==p2Template;
  const bool tileRecode=recoded && recodeStep==3 && recodeCDF>=4 && stream[4]==130 &&
                        stream[6]==1 && stream[7]==17;
  if (tiledRank || tileRecode) {
    ck(nY>1 && nC>1 && !cfl && !recode && jobs[nY].compactQ && jobs[nY+nC].compactQ);
    if (tiledRank) ck(stream[6]==67 && stream[7]==83);
  } else ck(nC==1 || (!cfl && !recoded && !recode && !(stream[6]&0xc6)));
  const int cross=(stream[7]>>4)&1,linked=(stream[7]>>5)&1,carry=(stream[7]>>6)&1,profile=stream[7]>>7;
  ck(!profile || ((experiment & X_MACRO) && coarseWrap.empty()));
  ck(!linked || (!cfl && (experiment & X_BLOCK) && !(flags & 64)));
  ck(!cross || (!cfl && (experiment & X_BLOCK)));
  const int richDecoder=stream[6]>>6,detail=(stream[6]>>4)&1,wideKernel=(stream[6]>>5)&1;
  const int qweight=(stream[6]>>3)&1;
  const int sampled=(stream[7]>>3)&1,lowWide=signTV ? 0 : ((stream[4]-1)>>1)&1,cdfMode=((stream[4]-1)>>2)&3,stepMode=((stream[4]-1)>>4)&3,warpLuma=((stream[4]-1)>>6)&1,jointCfL=continuation || ((stream[4]-1)>>7);
  ck(!(mesh || lean) || (jointCfL && nY==1 && nC==1 && !lift));
  ck(!jointCfL || (!cfl && (experiment & X_BLOCK)));
  const bool ranked=stream[4]==p1Ranked || tiledRank || signTV;
  const bool boundary=stream[4]==p1Boundary || ranked;
  const bool projected=stream[4]==p1Projected || boundary;
  const bool cascade=stream[4]==p1Cascade || projected;
  if (cascade) ck((tiledRank || (nY==1 && nC==1)) && richDecoder==1 && carry &&
                  (stream[7]&6)==2 && (stream[6]&6)==2);
  ck(!stepMode || (richDecoder==1 && !recode && (stepMode<=2 || cascade)));
  const bool toMotif=recoded && recodeStep==3 && recodeCDF>=7 && cascade;
  ck(!recodeStep || (recodeRich==1 && recodeCarry && (recodeStep<=2 || (recodeStep==3 && (tileRecode || (toMotif && tiledRank) || (nY==1 && nC==1)) && jointCfL && !lowWide && !warpLuma))));
  ck(!cdfMode || (richDecoder==1 && !recode));
  ck(!recodeCDF || (recodeRich==1 && recodeCarry && !(recodeExtra&2)));
  ck(!(detail || qweight || sampled || lowWide || warpLuma) || (experiment & X_MACRO));
  ck(!wideKernel || (experiment & (X_MACRO|X_LONG64|X_RECT_WIDE))==(X_MACRO|X_LONG64|X_RECT_WIDE));
  const bool transcode=recoded && recodeStep==3 && (stream[4]==p1Fixed || toMotif) && richDecoder==1 && carry &&
                       (stream[7]&6)==2 && (stream[6]&6)==2;
  ck(!richDecoder || (experiment && (!recoded || transcode) && !(experiment & (X_DQ|X_TAIL))));
  const int spectral=(stream[7]>>1)&3,extraAC=(stream[6]>>1)&3;
  ck(!extraAC || (richDecoder<=2 && carry && (experiment & X_BLOCK)));
  ck(!recodeExtra || (recodeExtra<=3 && recodeRich<=2 && recodeCarry && (experiment & X_BLOCK)));
  ck(!(spectral || recodeSpectral) || (carry && richDecoder<3) || (recodeCarry && recodeRich<3));
  ck(!carry || (richDecoder && (experiment & X_BLOCK)));
  ck(!recodeCarry || (recodeRich && (!carry || transcode) && (experiment & X_BLOCK)));
  vector<uint16_t> cflY,cflU;
  const bool pairs=swift && cross && nC>1 && !linked && !carry && !extraAC;
  const bool deferFilter=output && patch && !patch->cross && !(experiment & X_SEAM_LAST) && fx && !original[4];
  // A complete tiled picture overwrites every sample. Its unfiltered Y
  // and U guides can be read directly from the shared 4K output.
  const bool direct=deferFilter && w==3840 && h==2160 && pairs && !cfl &&
      none_of(jobs.begin(),jobs.begin()+nY,[](const Job& j){return waveTile(j.bitstream);});
  V recon(direct?0:bytes);
  auto* pixels=direct?output->pixels:recon.data();
  if(direct)output->samples.resize(jobs.size());
  vector<vector<uint16_t>> guides(pairs?nC:0);
  struct Seed {
    decltype(AC::p) probabilities,slow;
    vector<AC::Specialist> experts;
    vector<uint8_t> age;
    vector<uint32_t> longP;
    array<uint16_t,12> means{};
    void receive(const AC& ac) {
      probabilities=ac.p; experts=ac.experts; slow=ac.slow;
      age=ac.cdfAge; longP=ac.cdfSlow;
      for (auto& model:experts) model.seen=uint16_t(min(int(model.seen),24));
      for (int i=0;i<12;++i) means[i]=ac.tailMean[i];
    }
    void start(AC& ac,int w=7) const {
      if (probabilities.empty()) return;
      ck(ac.p.size()==probabilities.size() && ac.experts.size()==experts.size());
      ck(ac.slow.size()==slow.size());
      for (size_t i=0;i<ac.p.size();++i) ac.p[i]=(w*probabilities[i]+(8-w)*2048+4)/8;
      for (size_t i=0;i<slow.size();++i) ac.slow[i]=(w*slow[i]+(8-w)*2048+4)/8;
      ck(ac.cdfAge.size()==age.size() && ac.cdfSlow.size()==longP.size());
      for (size_t i=0;i<age.size();++i) ac.cdfAge[i]=uint8_t(min(32,int(age[i])));
      for (size_t i=0;i<longP.size();++i) ac.cdfSlow[i]=(w*longP[i]+(8-w)*32768u+4)/8;
      ac.experts=experts;
      for (int i=0;i<12;++i) ac.tailMean[i]=means[i];
    }
  } seed,outSeed,uvSeed;
  const CoarseGuide guideGrid=coarseWrap.empty()?CoarseGuide{}:readCoarse(coarseWrap,w,h);
  const bool rows=direct && swift==9 && !(flags&64) && workers>=int(jobs.size());
  mutex lock;
  condition_variable readyRows;
  vector<int> produced(rows?jobs.size():0);
  bool failed=false;
  const auto decodeJob = [&](Job& job) {
    if (!job.compactQ && waveTile(job.bitstream)) {
      ck(!job.component && experiment && !recoded && !audit && !linked);
      V y;
      liftTile(job.rect.w,job.rect.h,lumaTileQ(job.bitstream),nullptr,0,y,job.bitstream);
      if ((experiment | (post?post->wanted:0)) & X_DEBLOCK) {
        job.edgeW=((job.rect.w+63)/64)*16+1;
        job.edges.assign(size_t(job.edgeW)*((job.rect.h+63)/64*16+1),0);
      }
      putPlane(recon,w,h,job,y);
      return;
    }
    const auto hdr=job.compactQ ? Header{3,10,flags,qm,job.rect.w,job.rect.h,job.compactQ,tools,0,0,{},false}
                               : readHeader(job.bitstream);
    const bool luma = job.component == 0;
    const int lumaVersion = hdr.qmProfile == 6 ? 16 : 15;
    ck(hdr.version == (luma ? lumaVersion : 3) && hdr.d == 10 && hdr.f == flags && hdr.tools == tools &&
       hdr.qm == qm && hdr.w == job.rect.w && hdr.h == job.rect.h && !hdr.tagged);
    const int index=int(&job-jobs.data());
    auto* samples=direct?&output->samples[index]:nullptr;
    Pic p(hdr.w, hdr.h, hdr.d, hdr.q, hdr.f, hdr.qm, false,
          V(job.bitstream.begin() + hdr.size, job.bitstream.end()), hdr.tools, hdr.qmProfile,samples);
    p.setExperiment(experiment);
    p.fastIntra=p.nativeFast=swift==9 && !Pic::envOn("INK_P2_SCALAR");
    p.cacheShape=swift==9;
    p.lumaExperiment=luma && (experiment & X_NEW);
    p.stepLift=luma && lift;
    p.boundaryMap=luma && ((experiment | (post?post->wanted:0)) & X_DEBLOCK);
    if (p.boundaryMap) p.lfEdges.assign(p.modeMap.size(),0);
    p.detailMode=luma && detail;
    p.wideKernel=luma && wideKernel;
    if (p.wideKernel || p.detailMode) p.io.p.resize(NCTX_R18+(p.wideKernel?9:2),2048);
    if (luma && !coarseWrap.empty()) {
      p.coarseGuide=&guideGrid;
      p.coarseX=job.rect.x; p.coarseY=job.rect.y;
      p.io.p.resize(NCTX_R18+11,2048);
    }
    if (luma && profile) { p.macroProfile=true; p.io.p.resize(NCTX_R18+64,2048); }
    if (luma && qweight) {p.macroQWeight=true;p.io.p.resize(NCTX_R18+72,2048);}
    if (luma && sampled) {p.macroIDIF=true;p.io.p.resize(NCTX_R18+76,2048);}
    if (luma && lowWide) {p.macroLow=true;p.io.p.resize(NCTX_R18+79,2048);}
    if (luma && warpLuma) {p.macroWarp=true;p.io.p.resize(NCTX_R18+85,2048);}
    vector<uint16_t> localY,localU;
    if (cross && job.component==2) {
      if (rows) localU.resize(size_t(hdr.w)*hdr.h);
      else if (pairs) localU=blockChroma420(pixels,w,h,job.rect);
      else if (nC>1) localU=cropGuide(cflU,(w+1)/2,job.rect);
      p.chromaUQ3=nC>1 ? &localU : &cflU;
    }
    if (!luma && ((cross && job.component==2) || ((extraAC|recodeExtra)&1))) p.io.p.resize(NCTX_R18+47,2048);
    if (!luma && jointCfL) {p.jointCfL=true;p.io.p.resize(NCTX_R18+102,2048);}
    if (luma && lean) { p.leanMode=true; p.io.p.resize(NCTX_R18+192,2048); }
    if (mesh) { p.surfaceMode=mesh; p.io.p.resize(NCTX_R18+192,2048); }
    if (richDecoder && luma) {
      p.io.stepSyntax=stepMode;
      p.io.enableRich(richDecoder); p.io.enableSpectral(spectral);
      if (extraAC&2) p.io.enableTwin();
      p.io.projected=projected; p.io.boundary=boundary; p.io.ranked=ranked; p.io.signTV=signTV;
      p.io.templateMRL=templateMRL;
      p.io.motif=motif;
      p.io.sparse=sparse; p.io.continuation=continuation; p.io.jointTemplate=jointTemplate;
      p.io.motionTemplate=motionTemplate; p.io.gradient=gradient; p.io.phaseTemplate=phaseTemplate; p.io.phaseColor=phaseColor;
      if (cdfMode || ranked) p.io.enableCountCDF(projected ? 1 : cdfMode);
      if (carry) seed.start(p.io);
    } else if (!luma && (extraAC&1)) {
      p.io.enableRich(1);
      p.io.stepSyntax=stepMode;
      p.io.projected=projected; p.io.boundary=boundary; p.io.ranked=ranked; p.io.signTV=signTV;
      p.io.templateMRL=templateMRL;
      p.io.motif=motif;
      p.io.sparse=sparse; p.io.continuation=continuation; p.io.jointTemplate=jointTemplate;
      p.io.motionTemplate=motionTemplate; p.io.gradient=gradient; p.io.phaseTemplate=phaseTemplate; p.io.phaseColor=phaseColor;
      if (cdfMode || ranked) p.io.enableCountCDF(projected ? 1 : cdfMode);
      if (extraAC&2) {
        p.io.enableTwin();
        if (job.component==2) uvSeed.start(p.io,4);
      }
    }
    if (adaptive || (packet.size()>=4 && !memcmp(packet.data(),"ICRK",4))) {
      ck(!richDecoder && !extraAC && jointCfL && cross && nY>1 && nC>1 && !recoded);
      tileEntropy(p.io,luma,models);
    }
    std::unique_ptr<AC> mirror;
    if (recodeRich && (luma || (recodeExtra&1))) {
      mirror=std::make_unique<AC>(true,V{},int(p.io.p.size()));
      mirror->xSyntax=experiment; mirror->stepSyntax=recodeStep;
      mirror->enableRich(luma?recodeRich:1); mirror->enableSpectral(luma?recodeSpectral:0);
      if (recodeExtra&2) mirror->enableTwin();
      mirror->projected=recodeStep==3 && recodeCDF>=2;
      mirror->boundary=recodeStep==3 && recodeCDF>=3;
      mirror->ranked=recodeStep==3 && recodeCDF>=4;
      mirror->signTV=recodeStep==3 && recodeCDF>=5;
      mirror->templateMRL=recodeStep==3 && recodeCDF>=6;
      mirror->motif=recodeStep==3 && recodeCDF>=7;
      mirror->sparse=recodeStep==3 && recodeCDF>=8;
      mirror->continuation=recodeStep==3 && recodeCDF>=9;
      mirror->jointTemplate=recodeStep==3 && recodeCDF>=10;
      mirror->motionTemplate=recodeStep==3 && recodeCDF>=11;
      mirror->gradient=recodeStep==3 && recodeCDF>=12;
      mirror->phaseTemplate=recodeStep==3 && recodeCDF>=13;
      mirror->phaseColor=recodeStep==3 && recodeCDF==14;
      if (recodeCDF) mirror->enableCountCDF(mirror->projected ? 1 : recodeCDF);
      if (luma && recodeCarry) outSeed.start(*mirror);
      if (job.component==2 && recodeExtra==3) uvSeed.start(*mirror,4);
      p.io.mirror=mirror.get();
    } else if (recoded && !recodeRich) {
      mirror=std::make_unique<AC>(true,V{},NCTX_X);
      mirror->xSyntax=recode;
      p.io.mirror=mirror.get();
      p.stepMirrorTools=hdr.tools;
    }
    if (luma && linked) {
      p.linkedFrame=recon.data(); p.linkedStride=w;
      p.linkedX=job.rect.x; p.linkedY=job.rect.y;
    }
    if (!luma && (experiment & X_BLOCK)) {
      if (pairs) p.lumaQ3=&guides[(&job-jobs.data()-nY)%nC];
      else {
        if (nC>1) localY=cropGuide(cflY,(w+1)/2,job.rect);
        p.lumaQ3=nC>1 ? &localY : &cflY;
      }
    }

    std::unique_ptr<NtTrace> trace;
    if (audit) { trace=std::make_unique<NtTrace>(); p.io.ntTrace=trace.get(); }
    if (audit) p.colorAudit.open(string(audit)+"."+to_string(&job-jobs.data())+".csv");
    unique_ptr<ColorMix> mix;
    unique_ptr<AC> encoder;
    if (mixed || target || (adaptive && tileMix.at(&job-jobs.data()))) {
      ck(adaptive || ((mesh==3 || mesh==0) && nY==1 && nC==1));
      mix=make_unique<ColorMix>(int(p.io.p.size()));
      mix->vectorMix=adaptive && !Pic::envOn("INK_P2_SCALAR");
      p.io.mixAdjust=mix.get();
      if (target) {
        encoder=make_unique<AC>(true,V{},1);
        p.io.calibratedOut=encoder.get();
      }
    }
    if(swift)p.io.swift.init(p.io.p.size(),swift==9 || (swift>=6 && luma),swift,job.component);
    auto* dst=pixels+sourcePos(w,h,job,0);
    const int stride=luma?w:(w+1)/2;
    int sent=0,got=0;
    if(rows) p.rowSync=[&](int y){
      // Publish completed rows only. CfL samples one extra luma row
      // below the current block. V waits for U (which already waited for Y).
      if(y>sent && job.component!=2){
        p.outputPlane10(dst,stride,sent,y);
        sent=y;
        {lock_guard<mutex> guard(lock);produced[index]=y;}
        readyRows.notify_all();
      }
      if(luma || y>=hdr.h || got==hdr.h)return;
      const bool u=job.component==1;
      const int end=min(hdr.h,y+64+int(u));
      auto r=job.rect;
      {unique_lock<mutex> guard(lock);
        readyRows.wait(guard,[&]{
          if(failed)return true;
          if(!u)return produced[index-nC]>=end;
          for(int k=0;k<nY;++k){
            auto a=jobs[k].rect;
            if(a.x>=2*(r.x+r.w) || a.x+a.w<=2*r.x || a.y+a.h<=2*(r.y+got))continue;
            if(produced[k]<min(a.h,2*(r.y+end)-a.y))return false;
          }
          return true;
        });
        ck(!failed);
      }
      r.y+=got;r.h=end-got;
      auto buf=u?blockLuma420(pixels,w,h,r):blockChroma420(pixels,w,h,r);
      auto& guide=u?guides[index-nY]:localU;
      copy(buf.begin(),buf.end(),guide.begin()+size_t(got)*r.w);
      got=end;
    };
    p.run();
    if(rows && job.component!=2)p.rowSync(hdr.h);
    if (target) {
      encoder->flushEnc();
      (*target)[job.component]=std::move(encoder->b);
    }
    if (luma && carry) seed.receive(p.io);
    if (luma && recodeCarry) outSeed.receive(*mirror);
    if (job.component==1 && extraAC==3) uvSeed.receive(p.io);
    if (job.component==1 && recodeExtra==3) uvSeed.receive(*mirror);
    if (trace) {
      const string dst=string(audit)+"."+to_string(&job-jobs.data())+".json";
      trace->finish(dst.c_str(),p.io.b,p.io.pos);
    }
    if (p.boundaryMap) { job.edgeW=p.W/4+1; job.edges=std::move(p.lfEdges); }
    if(!rows || job.component==2)p.outputPlane10(dst,stride);
    if (samples) p.rec.swap(*samples);
    if (mirror) {
      mirror->flushEnc();
      // ICT2 carries Q once per plane and no per-tile header.
      job.bitstream=job.compactQ ? std::move(mirror->b) : wrap(p,nullptr,flags,mirror->b);
    }
  };
  if(rows){
    // Submit in Y/U/V order. No waiting job precedes its producers.
    for(int i=0;i<nC;++i){
      auto r=jobs[nY+i].rect;
      guides[i].resize(size_t(r.w)*r.h);
    }
    runJobs(jobs,workers,[&](Job& job){
      try {decodeJob(job);}
      catch(...){
        {lock_guard<mutex> guard(lock);failed=true;}
        readyRows.notify_all();
        throw;
      }
    },0,int(jobs.size()));
  }else if (pairs) {
    // A chroma rectangle can straddle several Y tiles. Its last producer
    // can run U then V on the same worker, using the unfiltered Y guide.
    vector<unsigned> needed(nC);
    for (int i=0;i<nC;++i) {
      const Rect uv=jobs[nY+i].rect;
      for (int j=0;j<nY;++j) {
        const Rect y=jobs[j].rect;
        if (y.x<2*(uv.x+uv.w) && y.x+y.w>2*uv.x && y.y<2*(uv.y+uv.h) && y.y+y.h>2*uv.y)
          needed[i]|=1u<<j;
      }
    }
    atomic<unsigned> ready{0};
    runJobs(jobs,workers,[&](Job& job) {
      decodeJob(job);
      const unsigned bit=1u<<(&job-jobs.data()),done=ready.fetch_or(bit)|bit;
      for (int i=0;i<nC;++i) if ((needed[i]&bit) && (needed[i]&done)==needed[i]) {
        guides[i]=blockLuma420(pixels,w,h,jobs[nY+i].rect);
        decodeJob(jobs[nY+i]);
        decodeJob(jobs[nY+nC+i]);
      }
    },0,nY);
  } else if (experiment & X_BLOCK) {
    runJobs(jobs,(linked || carry || recodeCarry)?1:workers,decodeJob,0,nY);
    cflY=blockLuma420(recon.data(),w,h);
    if (cross) {
      runJobs(jobs,workers,decodeJob,nY,nC);
      cflU=blockChroma420(recon.data(),w,h);
      runJobs(jobs,workers,decodeJob,nY+nC,nC);
    } else runJobs(jobs,(extraAC==3 || recodeExtra==3)?1:workers,decodeJob,nY,2*nC);
  } else runJobs(jobs,workers,decodeJob);
  if (cfl) cflPlanes(recon.data(),recon.data()+size_t(2)*w*h,w,h,cfl,gains,0);
  if (recodeRich) {
    const int uvGrid=nC==1 ? 1 : nC==4 ? 2 : nC==9 ? 3 : 4;
    V out=packFrame(w,h,!(stream[4]&1) ? stream[28] : 1,!(stream[4]&1) ? stream[29] : 1,jobs,recodeRich,detail,wideKernel,cross,linked,int(recodeCarry),profile,qweight,recodeSpectral,recodeExtra,sampled,lowWide,recodeCDF&3,recodeStep,warpLuma,jointCfL,uvGrid,lift,recodeStep==3 ? max(0,recodeCDF-4) : 0);
    V merged(inner.begin(),inner.begin()+inner.size()-stream.size());
    append(merged,out);
    *recoded=filterStream(merged,table,patch);
  } else if (recoded) {
    V out=packFrame(w,h,!(stream[4]&1) ? stream[28] : 1,!(stream[4]&1) ? stream[29] : 1,jobs,0,detail,wideKernel,cross,linked,0,profile,qweight,0,0,sampled,lowWide);
    if (cfl) out=packCfl(out,gains,cfl);
    out=packExperiment(std::move(out),recode,lean?4:mesh);
    *recoded=filtered ? filterStream(out,table,patch) : std::move(out);
  }
  if (post) {
    layout=yuvLayout(w,h);
    post->jobs=std::move(jobs); post->body=body;
    return recon;
  }
  if (boundaryFilterOn(experiment)) {
    const int baseQ=lumaTileQ(jobs[0].bitstream);
    if (!control.empty() && !(experiment & X_SEAM_LAST)) guidedSeams(pixels,w,h,jobs,baseQ,nullptr,control);
    reduceEdges(pixels,w,h,jobs,baseQ,experiment & (control.empty() ? ~0 : ~X_TILE),workers,direct?&output->delta:nullptr);
  }
  layout=yuvLayout(w,h);
  // Only defer the last independent filter. Other layouts finish on CPU
  // and pass an identity table to the R5 shaders.
  if (deferFilter) {
    int* r5Patch=output->coeff;
    for (const auto& row:patch->coeff) r5Patch=copy(row.begin(),row.end(),r5Patch);
    for (int c=1;c<3;++c) for (const auto& row:table[c]) r5Patch=copy(row.begin(),row.end(),r5Patch);
    return recon;
  }
  if (patch) recon=patch->apply(recon,w,h,table,workers);
  else if (filtered) recon=experiment & X_RU ? applyRU(recon,w,h,table,ru,experiment & X_MIX_BANK) : experiment & X_WIENER ? orientedRestore(recon,w,h,table,workers) : applyFilter(recon,w,h,table,workers);
  if (experiment & X_SEAM_LAST) {
    ck(filtered && !control.empty());
    const int q=lumaTileQ(jobs[0].bitstream);
    if (phase) {
      ck((experiment & X_DEBLOCK) && (nY==1 ? control.size()==phaseGuardBytes
                                                    : control.size()>phaseGuardBytes));
      phaseGuard(recon,w,h,jobs,q,nullptr,V(control.begin(),control.begin()+phaseGuardBytes),phaseRing,workers);
      control.erase(control.begin(),control.begin()+phaseGuardBytes);
    } else if (longGrid) {
      ck((experiment & X_DEBLOCK) && control.size()>gridLongBytes);
      guardGridLong(recon,w,h,jobs,q,nullptr,V(control.begin(),control.begin()+gridLongBytes));
      control.erase(control.begin(),control.begin()+gridLongBytes);
    } else if (grid) {
      ck((experiment & X_DEBLOCK) && control.size()>16);
      guardGrid(recon,w,h,jobs,q,nullptr,V(control.begin(),control.begin()+16));
      control.erase(control.begin(),control.begin()+16);
    }
    if (offset) {
      ck(control.size()>offsetClasses);
      classOffset(recon,w,h,q,nullptr,V(control.begin(),control.begin()+offsetClasses));
      control.erase(control.begin(),control.begin()+offsetClasses);
    }
    if (contour) {
      ck(control.size()>contourBytes);
      guardContours(recon,w,h,jobs,q,nullptr,V(control.begin(),control.begin()+contourBytes));
      control.erase(control.begin(),control.begin()+contourBytes);
    }
    if (focus) {
      ck(control.size()>focusBytes);
      focusContours(recon,w,h,jobs,q,nullptr,V(control.begin(),control.begin()+focusBytes));
      control.erase(control.begin(),control.begin()+focusBytes);
    }
    if (fine) compactFine(recon,w,h,jobs,q,nullptr,control);
    else if (compact) compactSeams(recon,w,h,jobs,q,nullptr,control);
    else if (select) selectedSeams(recon,w,h,jobs,q,nullptr,control,entropy);
    else finalSeams(recon,w,h,jobs,q,nullptr,control);
  }
  if (isCompactHeader(packet)) {
    int mode=(adaptive || packet[3]=='J' || packet[3]=='K') ? 3 : packet[3]=='L' || packet[3]>='Q' ? 0 : packet[3]-(mixed?'M':'E');
    if(fx)mode=original[4];
    if(screenOn){ck(w==3840&&h==2160);tile.apply(recon,true);mode=0;}
    if (mode>0) finishColor(recon,w,h,mode);
  }
  return recon;
}

#include "recode_coeffs.inc"

void retunePost(char** a,const std::string& op) {
  const bool adaptive=op!="retune-post";
  const bool joint=op=="retune-joint" || op=="retune-fine";
  // workers, postfilter mask, gradient strength, guide, baseline, source, output, recon.
  const int flag=stoi(a[1]),fw=stoi(a[2]),guide=stoi(a[3]);
  ck(!(flag & ~(X_TILE|X_DEBLOCK|X_WIENER|X_RU|X_SEAM_LAST|X_MIX_BANK)) && validNext(flag|58929) && fw>=0 && fw<=128 && (guide==0 || (guide==1 && (flag & X_TILE)) || ((guide==2 || guide==3 || (guide>=4 && guide<=17 && (flag & X_DEBLOCK))) && (flag & X_SEAM_LAST))));
  InkLayout layout{}; V icc;
  PostOnly post{flag};
  V recon=decodeFrame(loadFile(a[4]),stoi(a[0]),layout,icc,nullptr,0,nullptr,&post);
  const auto src=loadFile(a[5]);
  ck(validNext(post.base|flag) && src.size()==recon.size());
  const int w=layout.w,h=layout.h, q=lumaTileQ(post.jobs[0].bitstream);
  const bool last=flag & X_SEAM_LAST;
  if (guide && !last) post.body=packSeams(post.body,guidedSeams(recon,w,h,post.jobs,q,src.data(),{}));
  reduceEdges(recon,w,h,post.jobs,q,flag & (guide?~X_TILE:~0),stoi(a[0]));
  auto table=fitFilter<21>(recon,src.data(),w,h,fw);
  for (auto& plane:table) for (auto& row:plane) for (int& c:row) c=c*3/4;
  const YBank legacy=table[0];
  PatchFilter patch;
  if (adaptive) {
    ck((flag & X_WIENER) && !(flag & X_RU));
    patch.fit(recon,src.data(),w,h,fw,op=="retune-fine");
    if (op=="retune-cc" || joint) {
      patch.cross=true;
      const auto luma=ChromaFilter::down(recon,w,h);
      const int cw=(w+1)/2,ch=(h+1)/2;
      for (int p=0;p<2;++p) {
        const size_t off=size_t(2)*(w*h+p*cw*ch);
        patch.cc[p].fit(recon.data()+off,luma.data(),src.data()+off,cw,ch);
      }
    }
  } else if (flag & X_WIENER) {
    fitOrientedY(recon,src.data(),w,h,table,fw);
    if (lineOption("INK_X_EDGE_BANK",0,0,1)) {
      // Keep the strong-edge bank, refit only flat and low-contrast
      // neighbourhoods with an unweighted sample-domain error.
      auto smooth=table;
      fitOrientedY(recon,src.data(),w,h,smooth,0);
      for (int k=0;k<2;++k) table[0][k]=smooth[0][k];
    }
  }
  RUInfo ru;
  if (flag & X_RU) {
    ru=fitRU(recon,src.data(),w,h,table[0],q,fw,flag & X_MIX_BANK ? &legacy : nullptr);
  }
  V out=adaptive ? patch.apply(recon,w,h,table,1) :
      flag & X_RU ? applyRU(recon,w,h,table,ru,flag & X_MIX_BANK) :
      flag & X_WIENER ? orientedRestore(recon,w,h,table) : applyFilter(recon,w,h,table);
  if (joint) patch.chooseChroma(recon,src,out,w,h,table);
  if (last && guide) {
    V g;
    if (guide>=14) g=phaseGuard(out,w,h,post.jobs,q,src.data(),{},guide==15);
    else if (guide==10) g=guardGridLong(out,w,h,post.jobs,q,src.data(),{});
    else if (guide>=4) g=guardGrid(out,w,h,post.jobs,q,src.data(),{});
    if (guide==5 || guide==7 || guide==9) append(g,classOffset(out,w,h,q,src.data(),{}));
    if ((guide==6 || guide==7)) append(g,guardContours(out,w,h,post.jobs,q,src.data(),{}));
    if (guide==17) append(g,focusContours(out,w,h,post.jobs,q,src.data(),{}));
    const auto payload=guide>=16 ? compactFine(out,w,h,post.jobs,q,src.data(),{}) : guide>=12 ? selectedSeams(out,w,h,post.jobs,q,src.data(),{},true,guide==13?28:8) :
        guide>=10 ? compactFine(out,w,h,post.jobs,q,src.data(),{}) :
        guide>=8 ? compactSeams(out,w,h,post.jobs,q,src.data(),{}) :
        guide>=2 ? selectedSeams(out,w,h,post.jobs,q,src.data(),{},guide>=3) : finalSeams(out,w,h,post.jobs,q,src.data(),{});
    append(g,payload);
    post.body=packSeams(post.body,g,guide>=14?guide-2:guide>=12?4:guide);
  }
  if (flag & X_RU) post.body=packRU(post.body,ru);
  const V stream=filterStream(packExperiment(std::move(post.body),post.base|flag,post.mesh),table,adaptive?&patch:nullptr);
  saveFile(a[6],stream);
  saveFile(a[7],out);
}

void decode(char** arg) {
  InkLayout layout{};
  V icc;
  saveFile(arg[2],decodeFrame(loadFile(arg[1]),stoi(arg[0]),layout,icc));
}

static void batchFine(const std::string& mode, const char* manifest, bool rgb) {
  ck(mode == "cpu" || mode == "d3d11" || mode == "d3d12" || mode == "vulkan");
#ifndef IPL_VK_BACKEND
  ck(mode != "vulkan");
#endif
  const bool pipe = strcmp(manifest,"-") == 0;
  std::ifstream file;
  if (!pipe) { file.open(manifest); ck(file.good()); }
  std::istream& input = pipe ? std::cin : static_cast<std::istream&>(file);
  if (pipe && rgb && mode != "cpu") {
    const auto start = FrameClock::now();
    warmD3d(mode);
    batchWarmMs = msSince(start);
  }
  for (std::string line; std::getline(input, line);) {
    if (line.empty()) continue;
    std::istringstream row(line);
    std::array<std::string, 9> values;
    std::array<char*, 9> params;
    for (size_t i = 0; i < params.size(); ++i) {
      ck(bool(row >> std::quoted(values[i])));
      params[i] = values[i].data();
    }
    row >> std::ws;
    ck(row.eof());
    encode(params.data(), true, mode, rgb);
    std::cout.flush();
  }
}

#include "region_score.inc"

}  // namespace

#include "speed_microbench.inc"

int main(int argc, char** argv) {
  struct Shutdown {
    ~Shutdown() {tileQueue.reset(); gpuQueue.reset();}
  } shutdown;
  try {
    const string command = argc > 1 ? argv[1] : "";
    if (argc == 3 && command == "speed-microbench") speedMicrobench(argv[2]);
    else if (argc == 2 && command == "dec-r5") {
      int workers; size_t size; string tag;
      R5Output output{};
      string mapped;
      unique_ptr<uint8_t,decltype(&unmapR5)> raw(nullptr,unmapR5);
      size_t capacity=0;
      while (cin>>workers>>size>>tag) {
        InkLayout layout{}; V icc;
        fill(begin(output.coeff),end(output.coeff),0);
        constexpr size_t bytes=3840*2160*3;
        ck(size>=8 && size<=(256u<<20));
        if (tag!=mapped || size>capacity) {
          capacity=max(size,bytes+sizeof(output.coeff));
          raw.reset(mapR5(tag.c_str(),capacity));
          ck(raw!=nullptr);
          mapped=tag;
        }
        output.pixels=raw.get();
        V packet(raw.get(),raw.get()+size);
        V data=decodeFrame(packet,workers,layout,icc,nullptr,0,nullptr,nullptr,0,false,0,0,0,0,nullptr,&output);
        ck(layout.w==3840 && layout.h==2160 && (data.empty() || data.size()==bytes));
        if (!data.empty()) memcpy(raw.get(),data.data(),bytes);
        memcpy(raw.get()+bytes,output.coeff,sizeof(output.coeff));
        cout.put('1').flush();
      }
    }
    else if (argc == 4 && command == "finish-r5") {
      V data=readRaster(argv[2],3840*2160*3);
      finishColor(data,3840,2160,3);
      saveFile(argv[3],data);
    }
    else if (argc == 11 && (command == "enc" || command == "enc-fine")) encode(argv + 2, command == "enc-fine");
    else if (argc == 11 && (command == "enc-fine-d3d11" || command == "enc-fine-d3d12"))
      encode(argv+2, true, command.substr(9));
    else if (argc == 11 && (command == "enc-rgbx" || command == "enc-rgbx-d3d11" || command == "enc-rgbx-d3d12"))
      encode(argv+2, true, command == "enc-rgbx" ? "cpu" : command.substr(9), true);
    else if (argc == 4 && (command == "batch-fine" || command == "batch-rgbx")) batchFine(argv[2],argv[3],command == "batch-rgbx");
    else if (argc == 6 && command == "split-rgbx") splitRgbFile(argv+2);
    else if (argc == 10 && (command == "retune-post" || command == "retune-alf" ||
                           command == "retune-cc" || command == "retune-joint" ||
                           command == "retune-fine")) retunePost(argv+2,command);
    else if (argc==5 && command=="mesh-test") {
      const int w=stoi(argv[2]),h=stoi(argv[3]);
      ck(w>0 && h>0 && w<=65535 && h<=65535 && I(w)*h<=50000000);
      const V raw=readRaster(argv[4],pictureSize(w,h));
      size_t offset=0;
      for (int k=0;k<3;++k) {
        const int a=k?(w+1)/2:w,b=k?(h+1)/2:h;
        Pic p(a,b,10,96,0,0,true,{});
        p.surfaceMode=1;p.src.resize(size_t(p.W)*p.H);
        for (int j=0;j<b;++j,offset+=2*a)
          for (int x=0;x<a;++x) p.src[size_t(j)*p.W+x]=raw[offset+2*x]+256*int(raw[offset+2*x+1]);
        cout<<p.planSurface()<<' '<<(a/128)*(b/128)<<' ';
      }
      cout<<'\n';
    }
    else if ((argc == 5 || argc == 8) && (command == "region-test" || command == "region-test-s"))
      regionTest(argc,argv+2,command=="region-test-s");
    else if (argc == 7 && command == "recode-coeffs") recodeCoeffs(argv+2);
    else if (argc == 4 && command == "compact-header") saveFile(argv[3],compactHeader(loadFile(argv[2])));
    else if (argc == 5 && command == "dec") decode(argv + 2);
    else if (argc == 6 && command == "recode-lines") {
      InkLayout layout{}; V icc, recoded;
      decodeFrame(loadFile(argv[4]),stoi(argv[2]),layout,icc,nullptr,stoi(argv[3]),&recoded);
      saveFile(argv[5],recoded);
    }
    else if (argc == 7 && command == "color-finish") {
      int w=stoi(argv[2]),h=stoi(argv[3]),mode=stoi(argv[4]);
      pictureSize(w,h);
      V frame=loadFile(argv[5]);
      ck(mode>=1 && mode<=8 && frame.size()==2*(size_t(w)*h+2*size_t((w+1)/2)*((h+1)/2)));
      finishColor(frame,w,h,mode);
      saveFile(argv[6],frame);
    }
    else if (argc == 4 && command == "color-mix") {
      V src=loadFile(argv[2]),icc;
      InkLayout layout{};
      ck(isCompactHeader(src) && (src[3]=='5' || src[3]=='L' || (src[3]>='E' && src[3]<='H')));
      array<V,3> tiles;
      decodeFrame(src,1,layout,icc,nullptr,0,nullptr,nullptr,0,false,0,0,0,0,&tiles);
      auto expanded=compactPacket(src,false);
      auto out=compactPacket(expanded,true,0,&tiles);
      auto alt=compactPacket(expanded,true,1,&tiles);
      if (alt.size()<out.size()) out=std::move(alt);
      out[3]=src[3]=='5' ? 'Q' : src[3]=='L' ? 'R' : uint8_t(src[3]-'E'+'M');
      saveFile(argv[3],out.size()<src.size()?out:src);
    }
    else if (argc == 6 && command == "audit") {
      InkLayout layout{}; V icc;
      saveFile(argv[4],decodeFrame(loadFile(argv[3]),stoi(argv[2]),layout,icc,argv[5]));
    }
    else throw runtime_error("enc|enc-fine[-d3d11|-d3d12]|enc-rgbx[-d3d11|-d3d12] W H Q workers grid speed input.yuv stream.ic3s recon.yuv | dec workers stream.ic3s output.yuv | batch-fine|batch-rgbx cpu|d3d11|d3d12|vulkan manifest|- | split-rgbx W H input.rgbx output.yuv");
    return 0;
  } catch (const exception& error) {
    cerr << error.what() << '\n';
    return 1;
  }
}
