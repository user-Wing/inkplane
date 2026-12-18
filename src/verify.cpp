#include "activity.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <stdexcept>
#include "residual_simd.hpp"
#include "forward_simd.hpp"
#include "tables.inc"

static void checkForward(std::mt19937& rng) {
  int src[1024], out[1024];
  for (int trial=0; trial<32; ++trial) {
    for (int& value:src) value=int(rng()%2047)-1023;
    forward4x4(src,out);
    for (int v=0; v<4; ++v) for (int u=0; u<4; ++u) {
      int64_t want=0;
      for (int j=0; j<4; ++j) for (int i=0; i<4; ++i)
        want+=int64_t(src[4*j+i])*DCT4[4*u+i]*DCT4[4*v+j];
      if (want!=out[4*v+u]) throw std::runtime_error("4x4 DCT mismatch");
    }
    for (int& value:src) value=int(rng()%2095105)-1047552;
    for (int h:{4,8,16,32}) for (int w:{8,16,32}) {
      auto m=h==4 ? DCT4 : h==8 ? DCT8 : h==16 ? DCT16 : DCT32;
      verticalDct8(m,src,w,h,out);
      for (int v=0; v<h; ++v) for (int u=0; u<w; ++u) {
        int64_t want=0;
        for (int j=0; j<h; ++j) want+=int64_t(src[j*w+u])*m[v*h+j];
        if (want!=out[v*w+u]) throw std::runtime_error("vertical DCT mismatch");
      }
    }
  }
  std::puts("107,520 vertical coefficients and 512 full 4x4 coefficients matched the scalar DCT");
}

// Independent fixed-point definition of both FP32 kernels.
static Cell reference(const std::vector<uint16_t>& pixels, PlaneLayout p, int x, int y) {
  int v[8][8], lo=1023, hi=0, sum=0, left=0, top=0;
  for (int j=0; j<8; ++j) for (int i=0; i<8; ++i) {
    int c=pixels[p.sample + std::min(y+j,int(p.height)-1)*p.width + std::min(x+i,int(p.width)-1)];
    v[j][i]=c; lo=std::min(lo,c); hi=std::max(hi,c);
    sum+=c; if (i<4) left+=c; if (j<4) top+=c;
  }
  const bool vertical=std::abs(sum-2*left)>=std::abs(sum-2*top);
  const int a=vertical?left:top, b=sum-a, coverage[]={0,0,0,1,3,4,4,4};
  int highPass=0, gain=0;
  for (int j=0; j<8; ++j) for (int i=0; i<8; ++i) {
    int c=v[j][i], f=coverage[vertical?i:j];
    int line=(4-f)*a+f*b;
    highPass+=std::abs(4*c-v[j][std::max(0,i-1)]-v[j][std::min(7,i+1)]
                          -v[std::max(0,j-1)][i]-v[std::min(7,j+1)][i]);
    gain+=std::abs(128*c-2*sum)-std::abs(128*c-line);
  }
  return {uint32_t(lo | (hi<<16)),uint32_t(highPass/256 | (std::max(0,gain)/8192)<<16)};
}

static void checkActivity(int w,int h,int pattern,std::mt19937& rng) {
  Activity result(w,h);
  const auto v=result.planes.back();
  std::vector<uint16_t> pixels(v.sample+v.width*v.height);
  for (auto p:result.planes) for (uint32_t y=0; y<p.height; ++y) for (uint32_t x=0; x<p.width; ++x) {
    auto& z=pixels[p.sample+y*p.width+x];
    switch (pattern) {
      case 0: z=1023; break;
      case 1: z=(x%8<4) ? 0 : 1023; break;
      case 2: z=(y%8<4) ? 1023 : 0; break;
      case 3: z=((x+y)&1)*1023; break;
      default: z=uint16_t(rng()&1023);
    }
  }
  std::vector<Cell> expected;
  for (auto p:result.planes) for (uint32_t y=0; y<p.rows(); ++y) for (uint32_t x=0; x<p.cols(); ++x)
    expected.push_back(reference(pixels,p,x*8,y*8));
  auto* bytes=reinterpret_cast<const uint8_t*>(pixels.data());
  for (std::string mode:{"cpu","d3d11","d3d12"}) {
    if (mode=="cpu") analyzeCpu(bytes,result);
    else analyzeD3d(mode,bytes,pixels.size()*2,result);
    if (std::memcmp(expected.data(),result.data.data(),expected.size()*sizeof(Cell))!=0)
      throw std::runtime_error("cell mismatch: "+mode+" "+std::to_string(w)+"x"+std::to_string(h));
  }
}

static void checkRgb(int w,int h,std::mt19937& rng) {
  Activity activity(w,h);
  const auto last=activity.planes.back();
  std::vector<uint8_t> rgb(size_t(4)*w*h), referenceBytes(2*(last.sample+last.width*last.height));
  for (auto& v:rgb) v=uint8_t(rng());
  for (int i=0; i<std::min(8,w*h); ++i) for (int c=0; c<3; ++c)
    rgb[4*i+c]=(i & (1<<c)) ? 255 : 0;
  auto raw=referenceBytes;
  splitRgb(rgb.data(),w,h,referenceBytes.data());
  // Independently check the integer matrix and rounding for every sample.
  static const int matrix[][3]={{3566836,11999065,1211315},{-1922201,-6466407,8388608},{8388608,-7619421,-769187}};
  for (int plane=0; plane<3; ++plane) {
    auto p=activity.planes[plane];
    int scale=plane ? 2 : 1;
    for (uint32_t y=0; y<p.height; ++y) for (uint32_t x=0; x<p.width; ++x) {
      int sum=0;
      for (int j=0; j<scale; ++j) for (int i=0; i<scale; ++i) {
        int k=4*(std::min(h-1,int(y)*scale+j)*w+std::min(w-1,int(x)*scale+i));
        int64_t dot=8388608LL+(plane ? 128LL<<24 : 0);
        for (int c=0; c<3; ++c) dot+=int64_t(matrix[plane][c])*rgb[k+c];
        sum+=std::clamp(int(dot>>24),0,255);
      }
      int want=((sum+(scale*scale)/2)/(scale*scale))*4;
      int at=2*(p.sample+y*p.width+x);
      if ((referenceBytes[at]+256*referenceBytes[at+1])!=want) throw std::runtime_error("BT.709 matrix mismatch");
    }
  }
  analyzeCpu(referenceBytes.data(),activity);
  const auto expected=activity.data;
  activity.prepareFine({41,27,23});
  for (std::string backend:{"d3d11","d3d12"}) {
    analyzeD3d(backend,referenceBytes.data(),referenceBytes.size(),activity);
    const auto lines=activity.fine;
    analyzeD3d(backend,rgb.data(),rgb.size(),activity,raw.data());
    if (raw!=referenceBytes || std::memcmp(expected.data(),activity.data.data(),expected.size()*sizeof(Cell)))
      throw std::runtime_error("RGB split or activity mismatch on "+backend);
    if (!lines.empty() && std::memcmp(lines.data(),activity.fine.data(),lines.size()*sizeof(FinePair)))
      throw std::runtime_error("RGB and native fine-line results differ on "+backend);
  }
}

static void checkFinePair() {
  Activity frame(16,8);
  frame.prepareFine({41,27,23});
  for (uint32_t bit=1; bit<(1u<<23); bit<<=1) {
    const FineLine a{bit,bit & 0xfffffu}, b{~bit & 0x7fffffu,~bit & 0xfffffu};
    const uint64_t tail=uint64_t(a.levels) | (uint64_t(b.geometry)<<20) | (uint64_t(b.levels)<<44);
    frame.fine[1]={a.geometry,uint32_t(tail),uint32_t(tail>>32)};
    for (bool second:{false,true}) {
      const auto got=frame.lineAt(0,8,0,8,8,second);
      const auto want=second ? b : a;
      if (got.geometry!=want.geometry || got.levels!=want.levels)
        throw std::runtime_error("fine pair round-trip mismatch");
    }
  }
}

// Draw in double precision. Refit the colors of the geometry actually
// returned by the shader and compare its reconstruction with the input.
static double coverage(int x,int y,int axis,int a,int slope,int span) {
  const double radius=4+(std::abs(slope)+1)/2, pos=8*(axis?x:y)-a-slope*(axis?y:x);
  auto ramp=[&](double p) { return std::clamp((p+radius)/(2*radius),0.0,1.0); };
  return ramp(pos)-(span ? ramp(pos-span) : 0);
}

static void checkFine(int bw,int bh,int axis,int slope,int span,bool flat) {
  Activity frame(71,67);
  frame.prepareFine({41,27,23});
  auto last=frame.planes.back();
  std::vector<uint16_t> src(last.sample+last.width*last.height,128);
  const int length=axis?bh:bw, extent=axis?bw:bh;
  const int a=4*(extent-1)-(slope*(length-1)+span)/2;
  for (auto p:frame.planes) {
    const int ox=(p.width/bw-1)*bw, oy=(p.height/bh-1)*bh;
    for (int j=0; j<bh; ++j) for (int i=0; i<bw; ++i) {
      double f=coverage(i,j,axis,a,slope,span);
      src[p.sample+(oy+j)*p.width+ox+i]=flat ? 128 : uint16_t(std::round(slope<0 ? 894-756*f : 138+756*f));
    }
  }
  for (std::string api:{"d3d11","d3d12"}) {
    analyzeD3d(api,reinterpret_cast<const uint8_t*>(src.data()),src.size()*2,frame);
    for (int plane=0; plane<3; ++plane) {
      auto p=frame.planes[plane];
      const int ox=(p.width/bw-1)*bw, oy=(p.height/bh-1)*bh;
      const auto line=frame.lineAt(plane,ox,oy,bw,bh);
      if (flat) {
        const auto other=frame.lineAt(plane,ox,oy,bw,bh,true);
        if (line.geometry || line.levels || other.geometry || other.levels)
          throw std::runtime_error("nonempty fine pair for flat block");
        continue;
      }
      double s=0, ss=0, sy=0, syy=0, sfy=0, err=0;
      const int c0=line.levels&1023, c1=line.levels>>10, n=bw*bh;
      for (int j=0; j<bh; ++j) for (int i=0; i<bw; ++i) {
        double f=coverage(i,j,line.axis(),line.intercept(),line.slope(),line.span());
        double y=src[p.sample+(oy+j)*p.width+ox+i], e=y-(c0+f*(c1-c0));
        s+=f; ss+=f*f; sy+=y; syy+=y*y; sfy+=f*y; err+=e*e;
      }
      const double det=ss-s*s/n, delta=det>0 ? (sfy-s*sy/n)/det : 0;
      const double lo=(sy-s*delta)/n, hi=lo+delta;
      if (!line.levels || (line.span()>0)!=(span>0) || err>0.075*(syy-sy*sy/n) ||
          std::abs(c0-std::clamp(lo,0.0,1023.0))>1 || std::abs(c1-std::clamp(hi,0.0,1023.0))>1) {
        std::fprintf(stderr,"%s plane %d %dx%d axis %d slope %d span %d -> axis %d a %d slope %d span %d relative SSE %.4f\n",
                     api.c_str(),plane,bw,bh,axis,slope,span,line.axis(),line.intercept(),line.slope(),line.span(),err/std::max(1.0,syy-sy*sy/n));
        throw std::runtime_error("fine fit missed the line or returned inconsistent levels");
      }
    }
  }
}

static void checkAlphaViewport() {
  const int sw=33, sh=17, w=34, h=18;
  RgbViewport view{sw,sh,sw,sh,true,nullptr};
  Activity activity(w,h);
  std::vector<uint8_t> rgba(sw*sh*4),composite(w*h*4),expected(w*h*3),got(expected.size());
  for (int i=0;i<sw*sh;i++) {
    rgba[4*i]=uint8_t(240+i%16); rgba[4*i+1]=255;
    rgba[4*i+2]=uint8_t(i); rgba[4*i+3]=uint8_t(3*i);
  }
  for (int y=0;y<h;y++) for (int x=0;x<w;x++) {
    const auto* p=rgba.data()+4*(std::min(y,sh-1)*sw+std::min(x,sw-1));
    for (int c=0;c<3;c++) composite[4*(y*w+x)+c]=uint8_t((p[c]*p[3]+255*(255-p[3])+127)/255);
  }
  splitRgb(composite.data(),w,h,expected.data());
  analyzeD3d("d3d12",rgba.data(),rgba.size(),activity,got.data(),&view);
  if (got!=expected) throw std::runtime_error("alpha-only viewport or repeated edge mismatch");
}

static void checkIntraMatrix() {
  const char* request=std::getenv("INK_D3D12_LINALG");
  if (!request || std::strcmp(request,"1")) return;
  constexpr int w=131,h=65;
  Activity frame(w,h);
  frame.rankIntra=true;
  frame.prepareFine({32,32,32},true);
  std::mt19937 rand(21);
  std::vector<uint16_t> src(w*h+2*((w+1)/2)*((h+1)/2));
  for (auto& p:src) p=rand()%1024;
  analyzeD3d("d3d12",reinterpret_cast<const uint8_t*>(src.data()),src.size()*2,frame);
  auto pixel=[&](int x,int y){return int(src[std::clamp(y,0,h-1)*w+std::clamp(x,0,w-1)]);};
  constexpr int slope[]={-8,-5,-2,0,2,5,8,12};
  for (int y=0;y<h;y+=8) for (int x=0;x<w;x+=8) {
    const auto cell=frame.data[y/8*((w+7)/8)+x/8];
    if ((cell.bounds>>16)-(cell.bounds&65535)<4) continue;
    std::array<std::pair<int,int>,16> scores;
    for (int k=0;k<16;++k) {
      int a[16];
      for (int i=0;i<16;++i) {
        const int u=2*(i%4)+1,v=2*(i/4)+1;
        const int z=std::max(-8,8*(k<8?u:v)-slope[k%8]*((k<8?v:u)+1));
        auto edge=[&](int j){return k<8?pixel(x+j,y-1):pixel(x-1,y+j);};
        a[i]=pixel(x+u,y+v)-((edge(z>>3)*(8-(z&7))+edge((z>>3)+1)*(z&7)+4)>>3);
      }
      for (int n=1;n<16;n*=2) for (int i=0;i<16;++i) if (!(i&n)) {
        const int r=a[i],s=a[i+n]; a[i]=r+s; a[i+n]=r-s;
      }
      int sum=0;
      for (int c:a) sum+=std::abs(c);
      scores[k]={sum,k+1};
    }
    std::sort(scores.begin(),scores.end());
    for (int k=0;k<2;++k)
      if (int((cell.detail>>(10+16*k))&31)!=scores[k].second)
        throw std::runtime_error("LinAlg SATD shortlist mismatch");
  }
  std::puts("LinAlg intra directions matched scalar Walsh-Hadamard");
}

int main() {
  try {
    checkIntraMatrix();
    checkFinePair();
    checkAlphaViewport();
    std::mt19937 rng(712);
    checkForward(rng);
    for (auto shape:std::array<std::array<int,2>,6>{{{4,8},{8,4},{8,8},{8,16},{16,8},{16,16}}})
      for (int axis:{0,1}) {
        checkFine(shape[0],shape[1],axis,0,0,true);
        checkFine(shape[0],shape[1],axis,0,0,false);
        checkFine(shape[0],shape[1],axis,2,0,false);
        checkFine(shape[0],shape[1],axis,-1,12,false);
      }
    std::puts("48 fine-line fixtures checked against independent FP64 on all planes and both GPU APIs");
    for (auto shape:std::array<std::array<int,2>,6>{{{1,1},{3,2},{7,13},{8,8},{17,19},{131,65}}})
      for (int pattern=0; pattern<5; ++pattern) checkActivity(shape[0],shape[1],pattern,rng);
    for (auto shape:std::array<std::array<int,2>,8>{{{1,1},{3,2},{1,17},{7,13},{8,8},{17,19},{131,65},{320,241}}})
      checkRgb(shape[0],shape[1],rng);
    int sums[1024], steps[1024], levels[1024];
    for (bool wide:{false,true}) {
      if (wide && !residualAvx512()) continue;
      for (int batch=0; batch<180; ++batch) {
        for (int i=0; i<1024; ++i) {
          steps[i]=1+rng()%4096;
          int64_t den=16384LL*steps[i];
          // Either side of every kind of tie, both signs, and dense random input.
          int limit=int((1072693248-den/2-2)/den);
          int near=int((rng()%(limit+1))*den+den/2+(i%3)-1);
          sums[i]=(i&2 ? int(rng()%1072693249) : near)*(i&1 ? -1:1);
        }
        quantizeDct10(sums,steps,levels,1024,wide);
        for (int i=0; i<1024; ++i) {
          int64_t den=16384LL*steps[i];
          int want=int((std::abs(int64_t(sums[i]))+den/2)/den)*(sums[i]<0?-1:1);
          if (levels[i]!=want) throw std::runtime_error("DCT rounding mismatch");
        }
      }
      std::printf("%s: 184320 quantization comparisons passed\n",wide?"AVX-512":"AVX2");
    }
    std::puts("30 activity fixtures passed on CPU, D3D11 and D3D12");
    std::puts("8 interleaved RGB split fixtures matched Q24 and native 420 on both GPU APIs");
    return 0;
  } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
