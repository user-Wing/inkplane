static void speedMicrobench(const char* path) {
  const auto input=readRaster(path,pictureSize(3840,2160));
  auto cpu=speedCpu();
  cout << "CPU " << cpu.avx2 << ' ' << cpu.avx512 << ' ' << cpu.vnni << ' '
       << cpu.gfni << ' ' << cpu.bmi1 << ' ' << cpu.bmi2 << ' ' << cpu.vbmi << '\n';
  constexpr int count=256,span=64;
  vector<int16_t> a(count*span),b(count*span);
  vector<int> x(count*span*span),y(count*span*span);
  for (int j=0;j<count;++j) {
    const int pos=((j*11293)%(3840*2160-span*span));
    for (int i=0;i<span*span;++i) {
      const int z=readSample(input.data(),pos+i);
      x[j*span*span+i]=z; y[j*span*span+i]=(z+8)&~15;
      if (i<span) {
        a[j*span+i]=int16_t(z-readSample(input.data(),pos));
        b[j*span+i]=int16_t(long64Basis[j%32][i]);
      }
    }
  }
  volatile int64_t checksum=0;
  const auto bench=[&](const char* tool,const char* name,int step,const auto& run) {
    const int repetitions=step;
    run(0);
    for (int rep=0;rep<5;++rep) {
      const auto before=FrameClock::now();
      int64_t total=0;
      for (int k=0;k<repetitions;++k) for (int i=0;i<count;++i) total+=run(i);
      checksum=total;
      const double ns=msSince(before)*1e6/(count*repetitions);
      cout << tool << ' ' << name << ' ' << rep+1 << ' ' << ns << ' ' << checksum << '\n';
    }
  };
  const auto dot=[&](const char* name,SpeedDot kernel) {
    for (int i=0;i<count;++i) ck(kernel(a.data()+i*span,b.data()+i*span)==speedDotScalar(a.data()+i*span,b.data()+i*span));
    bench("dct64-row",name,512,[&](int i) {return kernel(a.data()+i*span,b.data()+i*span);});
  };
  dot("scalar",speedDotScalar);
  if (cpu.avx2) dot("avx2",speedDotAvx2);
  if (cpu.avx512) dot("avx512",speedDot512);
  if (cpu.vnni) dot("vnni",speedDotVnni);
  for (int side:{8,16,32,64}) {
    const auto tool="block-sse-"+to_string(side);
    const auto sse=[&](const char* name,SpeedSse kernel) {
      for (int i=0;i<count;++i) {
        const auto p=x.data()+i*span*span,q=y.data()+i*span*span;
        ck(kernel(p,q,side,side,span)==speedSseScalar(p,q,side,side,span));
      }
      bench(tool.c_str(),name,256,[&](int i) {return kernel(x.data()+i*span*span,y.data()+i*span*span,side,side,span);});
    };
    sse("scalar",speedSseScalar);
    if (cpu.avx2) sse("avx2",speedSseAvx2);
    if (cpu.avx512 && side>=16) sse("avx512",speedSse512);
  }
}
