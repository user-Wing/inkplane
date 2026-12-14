  // Byte-aligned independent deflate segments with one shared zlib wrapper.
  const int step = channels * (png8 ? 1 : 2);
  const int pitch = 1 + step*w;
  // Keep zlib's 32-bit lengths bounded even for tiled images.
  const int count = max(1 + int((int64_t(pitch)*h) >> 29),
                        min({16,h,1+int((int64_t(w)*h-1)/180000)}));
  auto row = [&](int i) { return int(int64_t(i)*h/count); };
  vector<Job> parts(count);
  vector<uLong> sums(count);
  for(int i=0;i<count;++i) parts[i].component=i;
  runJobs(parts,16,[&](Job& job) {
    int i=job.component, begin=row(i), end=row(i+1);
    bool last=i+1==count;
    V scan(pitch);
    auto& dst=job.bitstream;
    z_stream stream{};
    ck(deflateInit2(&stream,1,Z_DEFLATED,-15,8,Z_DEFAULT_STRATEGY)==Z_OK);
    struct End {
      z_stream& stream;
      ~End(){deflateEnd(&stream);}
    } cleanup{stream};
    dst.resize(deflateBound(&stream,uLong(pitch)*(end-begin))+16);
    stream.next_out=dst.data();
    stream.avail_out=uInt(dst.size());
    uLong adler=1;
    bool simd=cpu::caps().width>=cpu::sse2;
    for(int y=begin;y<end;++y) {
      scan[0]=1;
      auto* dest=scan.data()+1;
      for(int x=0;x<w;++x) {
        size_t j=size_t(y)*w+x;
        for(int c=0;c<channels;++c) {
          unsigned v=c==3 ? getLE(a,2*j,2) : getLE(rgb,6*j+2*c,2);
          if(bits==10 && c!=3) v=(v*65535+511)/1023;
          if(bits==8 && c!=3 && !png8) v*=257;
          if(!png8) *dest++=uint8_t(v>>8);
          *dest++=uint8_t(v);
        }
      }
      int pos=pitch;
      if(simd) while(pos>=17+step) {
        pos-=16;
        auto* q=scan.data()+pos;
        auto cur=_mm_loadu_si128((const __m128i*)q);
        auto prev=_mm_loadu_si128((const __m128i*)(q-step));
        _mm_storeu_si128((__m128i*)q,_mm_sub_epi8(cur,prev));
      }
      while(--pos>step) scan[pos]-=scan[pos-step];
      adler=adler32(adler,scan.data(),pitch);
      stream.next_in=scan.data();
      stream.avail_in=pitch;
      int flush=y+1<end ? Z_NO_FLUSH : last ? Z_FINISH : Z_SYNC_FLUSH;
      int status=deflate(&stream,flush);
      ck(status==(flush==Z_FINISH ? Z_STREAM_END : Z_OK) && !stream.avail_in && stream.avail_out);
    }
    sums[i]=adler;
    dst.resize(stream.total_out);
  },0,count);
  size_t space=64;
  for(auto& part:parts) space+=part.bitstream.size()+12;
  out.reserve(space+out.size());
  chunk("IDAT",{0x78,0x01});
  uLong adler=1;
  for(int i=0;i<count;++i) {
    chunk("IDAT",parts[i].bitstream);
    adler=adler32_combine(adler,sums[i],pitch*(row(i+1)-row(i)));
  }
  V trailer;
  big(trailer,adler);
  chunk("IDAT",trailer);
