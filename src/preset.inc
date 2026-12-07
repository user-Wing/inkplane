// SVT-AV1 v4.3.0 quantizer_to_qindex followed by its 10-bit AC QTX table.
static constexpr int crfSteps[64] = {
  4,16,27,40,55,71,88,105,122,140,158,177,195,213,231,249,
  267,284,302,319,337,354,371,388,409,441,474,506,539,571,604,652,
  700,749,797,857,922,986,1058,1138,1218,1314,1411,1519,1631,1759,1895,2039,
  2199,2371,2555,2755,2971,3203,3455,3731,4028,4348,4692,5068,5476,5916,6512,7312
};

static int frameQuantizer(int preset,int crf,const uint8_t* pixels,int w,int h,bool rgb,bool alpha) {
  // Sample at most 128 x 128 luma values before GPU line fitting. Alpha uses
  // the same white matte as the lossy input pipeline.
  const int dx=(w+127)/128,dy=(h+127)/128;
  int count=0;
  double sum=0;
  for (int y=dy/2;y<h;y+=dy) for (int x=dx/2;x<w;x+=dx) {
    const size_t i=size_t(y)*w+x;
    if (rgb) {
      const auto* p=pixels+4*i;
      double luma=(.2126*p[0]+.7152*p[1]+.0722*p[2])/255;
      sum+=alpha ? 1-(1-luma)*p[3]/255 : luma;
    } else sum+=readSample(pixels,int(i))/1023.;
    ++count;
  }
  static constexpr double anchorScale[]={.916,.926,.964};
  const double anchor=(19+65*sum/count)*anchorScale[preset-1];
  double step=anchor*crfSteps[crf]/crfSteps[36];
  if (crf>36) {
    const double last=std::min(512.,anchor*crfSteps[63]/crfSteps[36]);
    step=anchor+(last-anchor)*(crfSteps[crf]-crfSteps[36])/(crfSteps[63]-crfSteps[36]);
  }
  return std::clamp(int(std::lround(step)),1,512);
}

static InkLayout yuvLayout(int w,int h) {
  return {w,h,"yuv420p10le",2,1,13,1,2}; // Full-range BT.709, sRGB transfer, centered chroma.
}

// ICL1 stores the native tightly packed pixel format, color tags and ICC.
// All integers are little endian. The CRC covers everything after byte 7.
static V packLossless(const uint8_t* data,size_t bytes,const InkLayout& l,
                      const uint8_t* icc,size_t iccSize,int preset) {
  pictureSize(l.w,l.h,1u<<29);
  const auto* end=static_cast<const char*>(memchr(l.format,0,sizeof(l.format)));
  ck(data && end && end!=l.format && bytes>0 && bytes<=16ull*l.w*l.h+1024 && bytes<=992u*1024*1024 &&
     iccSize<=16*1024*1024 && (!iccSize || icc) && preset>=1 && preset<=3);
  V out{'I','C','L','1',0,0,0,0};
  putLE(out,l.w,2); putLE(out,l.h,2);
  putLE(out,uint32_t(bytes),4); putLE(out,uint32_t(iccSize),4);
  out.insert(out.end(),{l.range,l.primaries,l.transfer,l.space,l.chroma,uint8_t(end-l.format)});
  out.insert(out.end(),l.format,end);
  if (iccSize) out.insert(out.end(),icc,icc+iccSize);
  const size_t pos=out.size();
  uLongf size=compressBound(uLong(bytes));
  out.resize(pos+size);
  constexpr int levels[]={9,6,1};
  ck(compress2(out.data()+pos,&size,data,uLong(bytes),levels[preset-1])==Z_OK);
  out.resize(pos+size);
  uint32_t crc=crc32(out,8);
  for (int i=0;i<4;++i) out[4+i]=uint8_t(crc>>(8*i));
  return out;
}

static V unpackLossless(const V& stream,InkLayout& l,V& icc) {
  ck(stream.size()>=27 && crc32(stream,8)==getLE(stream,4,4));
  l={};
  l.w=int(getLE(stream,8,2)); l.h=int(getLE(stream,10,2));
  pictureSize(l.w,l.h,1u<<29);
  uLongf raw=uLong(getLE(stream,12,4));
  const size_t profile=getLE(stream,16,4), name=stream[25], off=26+name+profile;
  ck(raw && raw<=16ull*l.w*l.h+1024 && raw<=992u*1024*1024 && name && name<sizeof(l.format) &&
     profile<=16*1024*1024 && off<stream.size() && !memchr(stream.data()+26,0,name));
  l.range=stream[20]; l.primaries=stream[21]; l.transfer=stream[22]; l.space=stream[23]; l.chroma=stream[24];
  memcpy(l.format,stream.data()+26,name);
  icc.assign(stream.begin()+26+name,stream.begin()+off);
  V result(raw);
  uLong compressed=uLong(stream.size()-off);
  ck(uncompress2(result.data(),&raw,stream.data()+off,&compressed)==Z_OK &&
     raw==result.size() && compressed==stream.size()-off);
  return result;
}
