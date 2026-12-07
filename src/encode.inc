static V readRaster(const char* path, size_t bytes) {
  ifstream file(path, ios::binary | ios::ate);
  ck(file && file.tellg() == streamoff(bytes));
  V input(bytes);
  file.seekg(0);
  ck(bool(file.read(reinterpret_cast<char*>(input.data()), bytes)));
  return input;
}

static void splitRgbFile(char** arg) {
  const int w=stoi(arg[0]), h=stoi(arg[1]);
  V native(pictureSize(w,h));
  V rgb=readRaster(arg[2],size_t(w)*h*4);
  splitRgb(rgb.data(),w,h,native.data());
  saveFile(arg[3],native);
}

static thread_local double batchWarmMs = 0;

void encode(char** arg, bool finerChroma, const std::string& backend = "cpu", bool rgbInput = false,
            const uint8_t* pixels = nullptr, const RgbViewport* viewport = nullptr, V* packet = nullptr,
            std::ostream& log = std::cout) {
  const auto start = FrameClock::now();
  const double cpuStart = processCpuMs();
  const int w = stoi(arg[0]), h = stoi(arg[1]);
  const std::string mode=arg[5], rate=arg[2];
  const auto plus=mode.find('+');
  const std::string core=mode.substr(0,plus);
  bool route=false,tree=false,hier=false;
  for(auto at=plus;at!=std::string::npos;) {
    const auto next=mode.find('+',at+1);
    const auto flag=mode.substr(at+1,next==std::string::npos ? next:next-at-1);
    if(flag=="route" && !route) route=true;
    else if(flag=="tree" && !tree) tree=true;
    else if(flag=="hpcm" && !hier) hier=true;
    else throw runtime_error("Unknown or duplicate experiment flag");
    at=next;
  }
  ck(plus==std::string::npos || (core=="p1" || core=="p2"));
  const int preset=core=="p1" ? 1 : core=="p2" ? 2 : core=="p3" ? 3 : 0;
  const bool useCrf=rate.rfind("crf",0)==0;
  const int crf=useCrf ? stoi(rate.substr(3)) : -1;
  if (useCrf && (!preset || crf<0 || crf>63 || rate!="crf"+std::to_string(crf)))
    throw runtime_error("CRF requires p1, p2 or p3 and an integer in [0,63]");
  int q=useCrf ? 1 : stoi(rate);
  const int workers = stoi(arg[3]), grid = stoi(arg[4]), speed = preset ? 8 : stoi(mode);
  ck(workers >= 1 && workers <= 32 && grid >= 1 && grid <= 4 && speed >= 0 && speed <= 8 && q >= 1 && q <= 512);
  if ((rgbInput || backend != "cpu") && speed < 7) throw runtime_error("RGBX or Direct3D source analysis requires speed 7 or 8");
  if (speed == 8 && backend == "cpu" && crf!=0) throw runtime_error("Speed 8 requires Direct3D fine line analysis");
  const size_t size = crf==0 ? pictureSize(w,h,1u<<29) : pictureSize(w,h);
  const size_t inputBytes = viewport ? size_t(viewport->w)*viewport->h*4 : rgbInput ? size_t(w)*h*4 : size;
  if (crf==0) ck(inputBytes<=992u*1024*1024);
  V input;
  if (!pixels) { input = readRaster(arg[6],inputBytes); pixels = input.data(); }
  const double inputMs = msSince(start);
  const bool writeRecon = strcmp(arg[8], "-") != 0;
  if (crf==0) {
    if (viewport && (viewport->w!=uint32_t(w) || viewport->h!=uint32_t(h) || viewport->correction))
      throw runtime_error("Lossless encoding requires the original raster and color profile");
    InkLayout layout=rgbInput ? InkLayout{w,h,"rgb0",2,1,13,0,0} : yuvLayout(w,h);
    if (viewport && viewport->alpha) strcpy_s(layout.format,"rgba");
    V stream=packLossless(pixels,inputBytes,layout,nullptr,0,preset);
    if (packet) *packet=std::move(stream); else saveFile(arg[7],stream);
    if (writeRecon) saveFile(arg[8],V(pixels,pixels+inputBytes));
    log << "{\"preset\":" << preset << ",\"crf\":0,\"lossless\":true}\n";
    return;
  }
  if (useCrf) q=frameQuantizer(preset,crf,pixels,viewport ? viewport->w : w,viewport ? viewport->h : h,
                               rgbInput,viewport && viewport->alpha);
  const double rateMs=msSince(start)-inputMs;
  const bool restore=preset==1 || preset==2;
  V recon(writeRecon || restore ? size : 0);
  const int nx = min(grid, cells(w)), ny = min(grid, cells(h));
  auto jobs = jobsFor(w, h, nx, ny);
  const auto prep = FrameClock::now();
  std::unique_ptr<Activity> activity;
  FrontTimes front;
  V converted(rgbInput ? size : 0);
  const auto* src = rgbInput ? converted.data() : pixels;
  double splitRgbMs = 0;
  if (speed >= 7) {
    activity = std::make_unique<Activity>(w,h);
    if (backend == "cpu") {
      if (rgbInput) {
        auto t = FrameClock::now();
        splitRgb(pixels,w,h,converted.data());
        splitRgbMs = msSince(t);
      }
      auto t = FrameClock::now();
      analyzeCpu(src, *activity);
      front.kernel = msSince(t);
    } else {
      activity->prepareFine({q, quantizer(q,1,finerChroma), quantizer(q,2,finerChroma)}, speed==8 && preset!=1);
      front = analyzeD3d(backend, pixels, inputBytes, *activity, rgbInput ? converted.data() : nullptr, viewport);
    }
  }
  const double prepMs = msSince(prep);
  const bool profile = Pic::envOn("INKPLANE_PROFILE");
  struct JobTime {
    double split, encode, recon, sampledFit;
    size_t stops15,tree15,rect15;
    size_t fits, fitSamples, pruned, flat, noise, gpuLookups, gpuCandidates, stepUsed;
  };
  std::vector<JobTime> times(jobs.size());
#ifdef INK_STAGE_PROFILE
  StageSampler sampler(jobs.size());
#endif
  auto poolStart = FrameClock::now();
  runJobs(jobs, workers, [&](Job& job) {
    const bool luma = job.component == 0;
    const auto& r = job.rect;
    auto& time = times[&job-jobs.data()];
    Pic p(r.w, r.h, 10, quantizer(q, job.component, finerChroma), flags, qm, true, {}, tools, luma ? 5 : 0);
    p.rd = p.partRd = p.pixelRdoq = p.extraRailSlope = true;
    p.trial = 3; p.rdMinLeaf = 4; p.rdLambdaQ8 = 48; p.stepMode = 2; p.residualSearch = luma;
    if (luma && speed > 0) p.quantSearch = speed >= 3 ? 2 : 1;
    if (luma && speed == 2) { p.rdMinLeaf = 8; p.stepMode = 1; }
    if (luma && speed >= 4) { p.stepMode = 1; p.extraRailSlope = false; }
    if (luma && speed == 5) p.proposeRail = false;
    if (luma && speed == 6) p.stepMode = 0;
    if (activity) {
      auto layout = activity->planes[job.component];
      p.activity = {activity->data.data()+layout.cell+(r.y/8)*layout.cols()+r.x/8, int(layout.cols()),
                    (r.w+7)/8, (r.h+7)/8};
      if (!luma) { p.quantSearch = 1; p.extraRailSlope = false; }
      p.preset = preset;
      p.fastPartition = speed == 8 && preset!=1;
      if (p.fastPartition) {
        p.proposeRect = false;
        if (!luma) p.quantSearch = 2;
      }
      if (!activity->fine.empty()) {
        p.stepMode = 2;
        p.fineFrame = activity.get(); p.finePlane = job.component; p.gpuX = r.x; p.gpuY = r.y;
      }
    }
    p.route15=route; p.advanced15=tree; p.hier15=hier && luma;
    if(const char* folder=getenv("INK15_TRACE")) {
      p.train15.open(std::string(folder)+"-"+std::to_string(&job-jobs.data())+".csv");
      ck(bool(p.train15));
    }
    p.profile = profile;
    int stride = luma ? w : (w+1)/2;
    auto offset = sourcePos(w,h,job,0);
    auto t = FrameClock::now();
    p.inputPlane10(src+offset, stride);
    time.split = msSince(t);
    t = FrameClock::now();
    {
#ifdef INK_STAGE_PROFILE
      ActiveJob active(sampler.jobs[&job-jobs.data()]);
#endif
      p.run();
    }
    time.encode = msSince(t);
    time.stops15=p.routeStops15; time.tree15=p.treeStops15; time.rect15=p.routedRect15;
    time.fits = p.stepFits; time.fitSamples = p.fitSamples; time.sampledFit = p.fitSampleMs;
    time.pruned = p.stepPruned; time.flat = p.flatLeaves; time.noise = p.noiseTrials;
    time.gpuLookups = p.fineLookups; time.gpuCandidates = p.fineCandidates;
    time.stepUsed = p.stepCounts[1] + p.stepCounts[4];
    t = FrameClock::now();
    job.bitstream = wrap(p, nullptr, flags, p.io.b);
    if (!recon.empty()) p.outputPlane10(recon.data()+offset, stride);
    time.recon = msSince(t);
  });
  const double poolMs = msSince(poolStart);
#ifdef INK_STAGE_PROFILE
  sampler.finish();
#endif
  auto t = FrameClock::now();
  V stream=packFrame(w,h,nx,ny,jobs);
  const auto filterStart=FrameClock::now();
  if (restore) {
    auto table=preset==1 ? fitFilter<7>(recon,src,w,h) : fitFilter<21>(recon,src,w,h);
    if (preset==2)
      for (auto& plane:table) for (auto& row:plane) for (int& c:row) c=c*3/4;
    stream=filterStream(stream,table);
    if (writeRecon) recon=applyFilter(recon,w,h,table);
  }
  const double filterMs=restore ? msSince(filterStart) : 0;
  if (packet) *packet=std::move(stream); else saveFile(arg[7],stream);
  if (writeRecon) saveFile(arg[8], recon);
  const double outputMs = msSince(t), frameMs = msSince(start);
  const bool wide = residualAvx512();
  log << "{\"device\":" << std::quoted(front.device) << ",\"backend\":" << std::quoted(backend)
            << ",\"preset\":" << preset << ",\"crf\":" << crf << ",\"q\":" << q
            << ",\"rate_ms\":" << rateMs << ",\"restoration_ms\":" << filterMs
            << ",\"process_cpu_ms\":" << processCpuMs()-cpuStart << ",\"batch_warm_ms\":" << batchWarmMs
            << ",\"simd\":" << std::quoted(wide ? "AVX-512" : "AVX2") << ",\"frame_ms\":" << frameMs
            << ",\"input_ms\":" << inputMs << ",\"analysis_ms\":" << prepMs << ",\"init_ms\":" << front.init
            << ",\"upload_ms\":" << front.upload << ",\"kernel_ms\":" << front.kernel << ",\"wait_read_ms\":" << front.read
            << ",\"submit_ms\":" << front.submit << ",\"fence_ms\":" << front.wait << ",\"unpack_ms\":" << front.unpack
            << ",\"copy_in_gpu_ms\":" << front.copyIn << ",\"copy_out_gpu_ms\":" << front.copyOut
            << ",\"gpu_queue_wait_ms\":" << front.queueWait << ",\"coeff_ms\":" << front.coefficients << ",\"color_gpu_ms\":" << front.color
            << ",\"resize_x_gpu_ms\":" << front.horizontal << ",\"resize_y_pad_gpu_ms\":" << front.vertical
            << ",\"resize_gpu_ms\":" << front.horizontal+front.vertical
            << ",\"fine_gpu_ms\":" << front.fit << ",\"fine_read_bytes\":" << (activity ? activity->fine.size()*sizeof(FineLine) : 0)
            << ",\"rgb_input\":" << int(rgbInput) << ",\"cpu_rgb_split_ms\":" << splitRgbMs
            << ",\"read_bytes\":" << (backend == "cpu" ? 0 : activity->readBytes(rgbInput))
            << ",\"pool_ms\":" << poolMs << ",\"write_ms\":" << outputMs << ",\"jobs\":[";
  for (size_t i = 0; i < jobs.size(); ++i) {
    const auto& z = times[i];
    if (i) log << ',';
    log << "{\"plane\":" << jobs[i].component << ",\"route_stops\":" << z.stops15 << ",\"tree_stops\":" << z.tree15 << ",\"rect_skips\":" << z.rect15 << ",\"split_ms\":" << z.split << ",\"encode_ms\":" << z.encode
              << ",\"pack_recon_ms\":" << z.recon << ",\"step_fits\":" << z.fits << ",\"step_skipped\":" << z.pruned
              << ",\"gpu_fit_lookups\":" << z.gpuLookups << ",\"gpu_candidates\":" << z.gpuCandidates
              << ",\"cpu_fits\":" << z.fits-z.gpuLookups << ",\"step_used\":" << z.stepUsed
              << ",\"flat_leaves\":" << z.flat << ",\"noise_shortcuts\":" << z.noise
              << ",\"fit_samples\":" << z.fitSamples << ",\"fit_sample_ms\":" << z.sampledFit << '}';
  }
  log << "]";
#ifdef INK_STAGE_PROFILE
  const char* names[] = {"partition","prediction","forward","quant","coeff","inverse","state","recon","filter"};
  log << ",\"samples\":" << sampler.samples << ",\"worker_phase_ms\":{";
  for (size_t i=1; i<sampler.ms.size(); ++i)
    log << (i==1 ? "" : ",") << std::quoted(names[i-1]) << ':' << sampler.ms[i];
  log << "}";
#endif
  log << "}\n";
  batchWarmMs = 0;
}
