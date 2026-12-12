#define INK_API __declspec(dllexport)
#include "ink_speed.cpp"

static thread_local V framePacket;
static thread_local std::string frameLog;

static int frameError(InkResult* out,const std::exception& e) {
  frameLog=e.what();
  *out={nullptr,0,frameLog.c_str()};
  return -1;
}

extern "C" __declspec(dllexport) int ink_warm(InkResult* out) {
  try { warmD3d("d3d12"); *out={}; return 0; }
  catch (const std::exception& e) { return frameError(out,e); }
}

extern "C" __declspec(dllexport) void ink_release() { releaseD3d(); }

static int frame(const uint8_t* pixels,int w,int h,int q,int speed,const RgbViewport* view,InkResult* out,
                 int preset=0,int crf=-1) {
  try {
    ck(pixels && (speed==7 || speed==8) && preset>=0 && preset<=3 && crf>=-1 && crf<=63);
    if (view) ck(view->w && view->h && view->w<=65535 && view->h<=65535 &&
                 uint64_t(view->w)*view->h < (1ull<<29) &&
                 view->contentW && view->contentH && view->contentW<=uint32_t(w) && view->contentH<=uint32_t(h));
    std::array<std::string,9> values={std::to_string(w),std::to_string(h),crf<0 ? std::to_string(q) : "crf"+std::to_string(crf),"8","3",
                                      preset ? "p"+std::to_string(preset) : std::to_string(speed),"-","-","-"};
    std::array<char*,9> args;
    for (size_t i=0;i<args.size();++i) args[i]=values[i].data();
    std::ostringstream log;
    encode(args.data(),true,"d3d12",view!=nullptr,pixels,view,&framePacket,log);
    frameLog=log.str();
    *out={framePacket.data(),int(framePacket.size()),frameLog.c_str()};
    return 0;
  } catch (const std::exception& e) { return frameError(out,e); }
}

extern "C" __declspec(dllexport) int ink_rgb(const uint8_t* pixels,int sw,int sh,int cw,int ch,int w,int h,
                                              int alpha,const uint32_t* correction,int q,int speed,InkResult* out) {
  RgbViewport view{uint32_t(sw),uint32_t(sh),uint32_t(cw),uint32_t(ch),bool(alpha),correction};
  return frame(pixels,w,h,q,speed,&view,out);
}
extern "C" __declspec(dllexport) int ink_yuv(const uint8_t* pixels,int w,int h,int q,int speed,InkResult* out) {
  return frame(pixels,w,h,q,speed,nullptr,out);
}

extern "C" INK_API int ink_rgb_preset(const uint8_t* pixels,int sw,int sh,int cw,int ch,int w,int h,
                                     int alpha,const uint32_t* correction,int q,int preset,int crf,InkResult* out) {
  if (preset<1 || preset>3) return frameError(out,std::invalid_argument("Expected preset 1..3"));
  RgbViewport view{uint32_t(sw),uint32_t(sh),uint32_t(cw),uint32_t(ch),bool(alpha),correction};
  return frame(pixels,w,h,q,8,&view,out,preset,crf);
}
extern "C" INK_API int ink_yuv_preset(const uint8_t* pixels,int w,int h,int q,int preset,int crf,InkResult* out) {
  if (preset<1 || preset>3) return frameError(out,std::invalid_argument("Expected preset 1..3"));
  return frame(pixels,w,h,q,8,nullptr,out,preset,crf);
}
extern "C" INK_API int ink_lossless(const uint8_t* pixels,int size,const InkLayout* layout,const uint8_t* icc,
                                   int iccSize,int preset,InkResult* out) {
  try {
    ck(layout && size>0 && iccSize>=0);
    framePacket=packLossless(pixels,size,*layout,icc,iccSize,preset);
    *out={framePacket.data(),int(framePacket.size()),nullptr};
    return 0;
  } catch (const std::exception& e) { return frameError(out,e); }
}
extern "C" INK_API int ink_alpha_pack(const uint8_t* packet,int size,int w,int h,
                                      const uint8_t* alpha,int alphaSize,InkResult* out) {
  try {
    lossless::checkFrame(w,h,16,0);
    ck(packet && size>=4 && alpha && alphaSize==2*w*h);
    framePacket=frameAlpha::pack(V(packet,packet+size),w,h,V(alpha,alpha+alphaSize));
    *out={framePacket.data(),int(framePacket.size()),nullptr};
    return 0;
  } catch (const std::exception& e) { return frameError(out,e); }
}
extern "C" INK_API int ink_alpha_split(const uint8_t* packet,int size,const uint8_t** alpha,
                                       int* alphaSize,InkResult* out) {
  try {
    ck(packet && size>=4 && alpha && alphaSize);
    static thread_local V plane;
    V color(packet,packet+size);
    int w,h;
    plane=frameAlpha::split(color,w,h);
    ck(!plane.empty());
    framePacket.swap(color);
    *alpha=plane.data(); *alphaSize=int(plane.size());
    *out={framePacket.data(),int(framePacket.size()),nullptr};
    return 0;
  } catch (const std::exception& e) { return frameError(out,e); }
}
extern "C" INK_API int ink_decode(const uint8_t* packet,int size,InkLayout* layout,const uint8_t** icc,
                                 int* iccSize,InkResult* out) {
  try {
    ck(packet && size>=4 && layout && icc && iccSize);
    static thread_local V profile;
    profile.clear();
    framePacket=decodeSingle(V(packet,packet+size),8,*layout,profile);
    *icc=profile.data(); *iccSize=int(profile.size());
    *out={framePacket.data(),int(framePacket.size()),nullptr};
    return 0;
  } catch (const std::exception& e) { return frameError(out,e); }
}
