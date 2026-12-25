static V readRaster(const char* path, size_t bytes, V input = {}) {
  unique_ptr<FILE, decltype(&fclose)> file(fopen(path,"rb"),fclose);
  ck(file && fseek(file.get(),0,SEEK_END)==0 && ftell(file.get())==int64_t(bytes));
  ck(fseek(file.get(),0,SEEK_SET)==0);
  input.resize(bytes);
  ck(fread(input.data(),1,bytes,file.get())==bytes);
  return input;
}

static void splitRgbFile(char** arg) {
  const int w=stoi(arg[0]), h=stoi(arg[1]);
  V native(pictureSize(w,h));
  V rgb=readRaster(arg[2],size_t(w)*h*4);
  splitRgb(rgb.data(),w,h,native.data());
  saveFile(arg[3],native);
}

// P1 phase contexts restarted per tile. No probability carry across workers.
static void tileEntropy(AC& ac,bool y,int models=0) {
  ac.stepSyntax=3;
  ac.enableRich(1);
  ac.enableSpectral(y?1:0);
  ac.projected=ac.boundary=ac.ranked=ac.signTV=ac.templateMRL=true;
  ac.motif=ac.sparse=ac.continuation=ac.jointTemplate=true;
  ac.motionTemplate=ac.gradient=ac.phaseTemplate=ac.phaseColor=true;
  const int depth=(models>>(y?0:2))&3;
  if(depth>=1)ac.gradient=false;
  if(depth>=2)ac.continuation=false;
  ac.enableCountCDF(1);
}

static thread_local double batchWarmMs = 0;

void encode(char** arg, bool finerChroma, const std::string& backend = "cpu", bool rgbInput = false,
            const uint8_t* pixels = nullptr, const RgbViewport* viewport = nullptr, V* packet = nullptr,
            std::ostream& log = std::cout) {
  const auto start = FrameClock::now();
  const double cpuStart = processCpuMs();
  const int w = stoi(arg[0]), h = stoi(arg[1]);
  const std::string mode=arg[5], rate=arg[2];
  const int preset=mode=="p1" ? 1 : mode=="p2" ? 2 : mode=="p3" ? 3 : 0;
  const bool useCrf=rate.rfind("crf",0)==0;
  const int crf=useCrf ? stoi(rate.substr(3)) : -1;
  if (useCrf && (!preset || crf<0 || crf>63 || rate!="crf"+std::to_string(crf)))
    throw runtime_error("CRF requires p1, p2 or p3 and an integer in [0,63]");
  int q=useCrf ? 1 : stoi(rate);
  const int workers = stoi(arg[3]), grid = stoi(arg[4]), speed = preset ? 8 : stoi(mode);
  ck(workers >= 1 && workers <= 32 && grid >= 1 && grid <= 4 && speed >= 0 && speed <= 8 && q >= 1 && q <= 512);
  if ((rgbInput || backend != "cpu") && speed < 7) throw runtime_error("RGBX or Direct3D source analysis requires speed 7 or 8");
  const size_t size = crf==0 ? pictureSize(w,h,1u<<29) : pictureSize(w,h);
  const size_t inputBytes = viewport ? size_t(viewport->w)*viewport->h*4 : rgbInput ? size_t(w)*h*4 : size;
  if (crf==0) ck(inputBytes<=992u*1024*1024);
  // A lane reads one entire frame before dispatch. Never reuse source contents.
  static thread_local V input;
  if (!pixels) { input = readRaster(arg[6],inputBytes,std::move(input)); pixels = input.data(); }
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
  pipe2::Frame pipe;
  pipe.mode=lineOption("INK_PIPE",0,0,3);
  const int intraMode=pipe.mode?lineOption("INK_P2_FAST",0,0,4):0;
  if(pipe.mode){
    ck(w==3840 && h==2160 && !viewport && !rgbInput && preset==2 && Pic::envOn("INK_P2_FINISH"));
    pipe.flags=lineOption("INK_ROUTE",0,0,524287);
    pipe.wide=q<=128 ? lineOption("INK_WIDE_BANK",0,0,5):0;
    if (intraMode) {
      ck(!(pipe.flags&507904));
      pipe.flags|=524288;
      if(pipe.mode==2)pipe.candidate=lineOption("INK_CAND",0,0,9);
    }
    if(pipe.wide){
      int start=0;
      for(int n:{8,16,32}){
        const int *a,*b;Pic::txMats(n,0,&a,&b);
        copy_n(a,n*n,pipe.matrices.fwd+start);copy_n(b,n*n,pipe.matrices.inv+start);
        start+=n*n;
      }
      start=0;
      for(auto item:{pair<int,int>{80,256},{336,1024},{1424,128},{1552,128}}){
        copy_n(ngQm3+item.first,item.second,pipe.matrices.weights+start);start+=item.second;
      }
    }
  }
  const int experiment=((pipe.flags&32)?X_IBC:0)|lineOption("INK_X_MASK",0,0,2147483647) |
                     (lineOption("INK_X_WIDE_RECT",0,0,1) ? X_RECT_WIDE : 0);
  ck(validNext(experiment));
  const bool lift=lineOption("INK_X_STEP_LIFT",0,0,1)!=0;
  const int kernelSearch=lineOption("INK_X_WIDE_KERNEL",0,0,3);
  ck(!kernelSearch || (experiment & (X_MACRO|X_LONG64|X_RECT_WIDE))==(X_MACRO|X_LONG64|X_RECT_WIDE));
  const int detail=lineOption("INK_X_MACRO_DETAIL",0,0,1);
  ck(!detail || (experiment & X_MACRO));
  ck(!(experiment & X_EXPLICIT) || (experiment & X_BLOCK));
  const int cfl=lineOption("INK_LINE_CFL",0,0,32);
  ck(!lift || (experiment && !cfl));
  const int wavelet=lineOption("INK_X_LIFT53",0,0,2);
  const int linked=lineOption("INK_X_LINK_TILES",0,0,1);
  ck(!linked || (!wavelet && !cfl && (experiment & X_BLOCK) && !(flags & 64)));
  ck(!wavelet || (experiment && !cfl && restore));
  const int lowWide=lineOption("INK_X_MACRO_LOW",0,0,1);
  ck(!lowWide || (!wavelet && (experiment & X_MACRO)));
  const int sampled=lineOption("INK_X_MACRO_IDIF",0,0,1),project=lineOption("INK_X_RAIL_PROJECT",0,0,2);
  const int warpLuma=lineOption("INK_X_MACRO_WARP",0,0,3);
  ck(!(sampled || project || warpLuma) || (!wavelet && (experiment & X_MACRO)));
  ck(!warpLuma || !project);
  const int qweight=lineOption("INK_X_MACRO_QM",0,0,1);
  ck(!qweight || (!wavelet && (experiment & X_MACRO)));
  const int profileMode=lineOption("INK_X_MACRO_PROFILE",0,0,1);
  ck(!profileMode || ((experiment & X_MACRO) && !wavelet));
  const int coarseCell=lineOption("INK_X_COARSE_PRED",0,0,64);
  ck(!coarseCell || ((coarseCell==32 || coarseCell==64) && !cfl && (experiment & X_MACRO)));
  ck(!cfl || ((cfl==16 || cfl==32) && backend!="cpu"));
  const int bonus[]={lineOption("INK_LINE_Y",0,-256,256),lineOption("INK_LINE_U",0,-256,256),
                     lineOption("INK_LINE_V",0,-256,256)};
  // The fine-Q negatives have high measured noise despite smooth thumbnails.
  // Sample a non-periodic grid of mixed derivatives, never the file name.
  const int pricing=pipe.mode?lineOption("INK_PRICE",0,0,4):0;
  int ending=pipe.mode?lineOption("INK_FINISH",3,0,10):3;
  int detailSum=0,countDetail=0;
  if(ending>=9 && q<=18){
    auto s=reinterpret_cast<const uint16_t*>(pixels);
    for(int y=1;y<h;y+=13)for(int x=1+(y%11);x<w;x+=13){
      int k=y*w+x;
      detailSum+=abs(s[k]-s[k-1]-s[k-w]+s[k-1-w]);++countDetail;
    }
  }
  if(ending>=9)ending=(q<=18&&5*detailSum>=4*countDetail)?(ending==9?0:7):3;
  PhaseTile tile;
  V conditioned;
  if(pipe.mode){
    tile.detect(pixels,lineOption("INK_PERIOD",0,0,4));
    if(tile.period){
      conditioned.assign(pixels,pixels+size);
      tile.apply(conditioned,false);pixels=conditioned.data();
      ending=0;
    }
  }
  const bool guard=pipe.mode && !tile.period && q<=lineOption("INK_FINE_GUARD",0,0,24);
  if(!guard && (pipe.candidate==5 || pipe.candidate>=7))pipe.candidate=0;
  if(pipe.wide && pipe.mode==2 && intraMode && !pipe.candidate)
    pipe.screen=lineOption("INK_GPU_SEARCH",0,0,7);
  if(guard && pipe.screen>=6)pipe.screen=5;
  if(guard)pipe.flags&=~(2|64);
  const int fineUv=tile.period?lineOption("INK_PHASE_UV",0,0,4):ending!=3?lineOption("INK_FINE_UV",0,0,4):0;
  const int uvPercent=lineOption("INK_LINE_UV_Q",100,50,250);
  const auto planeQ=[&](int i) {
    int residualQ=q;
    if(i && fineUv){
      residualQ=fineUv==1?max(1,(q*3+2)/4):fineUv==2?max(1,(q+1)/2):max(1,(q+1)/2);
      if(fineUv>=3 && detailSum>8*countDetail)
        residualQ=fineUv==3?max(1,(q+2)/4):max(1,(q+3)/6);
    }
    int base=quantizer(residualQ,i,finerChroma);
    return i ? clamp((base*uvPercent+50)/100,1,512) : base;
  };
  ck(!(cfl && (experiment & X_BLOCK)));
  const int cross=lineOption("INK_X_CROSS_CHROMA",0,0,1),jointCfL=lineOption("INK_X_JOINT_CFL",0,0,1);
  const int mesh=jointCfL && grid==1 ? lineOption("INK_X_SURFACE",0,0,3) : 0;
  const bool lean=jointCfL && grid==1 && !mesh && lineOption("INK_X_LEAN",0,0,1);
  ck(!(cross || jointCfL) || (experiment & X_BLOCK));
  V gains,decorrelated;
  static thread_local V frameRecon;
  auto& recon=frameRecon;
  recon.resize(writeRecon || restore || cfl || boundaryFilterOn(experiment) || (experiment & X_BLOCK) ? size : 0);
  const int nx = min(grid, cells(w)), ny = min(grid, cells(h));
  const int uvGrid=min({lineOption("INKPLANE_SPEED_UV_GRID",1,1,4),cells((w+1)/2),cells((h+1)/2)});
  const int nC=uvGrid*uvGrid;
  vector<vector<uint16_t>> cflY(nC);
  ck(nC==1 || ((experiment & X_BLOCK) && !cfl));
  auto jobs=jobsFor(w,h,nx,ny,uvGrid);
  const auto prep = FrameClock::now();
  std::unique_ptr<Activity> activity;
  FrontTimes front;
  // At very fine quantization the pruned search can miss the quality target even at Q1.
  const bool precise=q<=8 && Pic::envOn("INK_P3_GUARD");
  const int budget=precise ? 4 : lineOption("INKPLANE_SPEED_BUDGET",0,0,5);
  const bool serial=Pic::envOn("INK_P2_SERIAL");
  const bool quick=Pic::envOn("INK_P2_FINISH");
  const bool fastPath=quick && !precise && Pic::envOn("INK_P3_PRUNE");
  if (quick && !serial && !Pic::envOn("INK_CLASSIC_ASYNC")) {
    static int poolSize=0;
    if (poolSize!=workers) {
      tileQueue=workers>1 ? std::make_unique<LanePool>(workers) : nullptr;
      poolSize=workers;
    }
    if (!gpuQueue && backend!="cpu") gpuQueue=std::make_unique<LanePool>(1);
  }
  const bool reuse=quick && !Pic::envOn("INK_P2_NO_REUSE");
  const bool tileAC=quick && !intraMode && !(pricing==3&&ending!=3) && (precise || Pic::envOn("INK_P2_ENTROPY"));
  if (quick) ck(w==3840 && h==2160 && nx==ny && nx>=2 && uvGrid>=2 &&
                cross && jointCfL && !linked && !cfl && !wavelet && !coarseCell &&
                !lift && !profileMode && !qweight && !detail && !kernelSearch &&
                !lowWide && !sampled && !warpLuma && !rgbInput && preset==2);
  const bool patchY=(!quick || Pic::envOn("INK_P2_PATCH")) && budget>=4 && restore && (experiment & X_WIENER) && !(experiment & (X_RU|X_SEAM_LAST));
  double prepMs=0;
  std::shared_future<void> analysis;
  struct JoinAnalysis {
    std::shared_future<void>& f;
    ~JoinAnalysis() { if (f.valid()) f.wait(); }
  } joinAnalysis{analysis};
  V converted(rgbInput ? size : 0);
  const auto* src = rgbInput ? converted.data() : pixels;
  CoarseGuide guideGrid;
  V coarseWrap;
  double splitRgbMs = 0;
  if (speed >= 7 && pipe.screen<6) {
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
      activity->singleLine=quick && !precise && Pic::envOn("INK_P3_LINE");
      activity->prepareFine({q,planeQ(1),planeQ(2)}, budget>=2 || (speed==8 && preset!=1 && preset!=2));
      const bool overlap=(backend=="d3d12" || quick) && !rgbInput && !viewport && !cfl && !coarseCell &&
                         (experiment & X_BLOCK) && size_t(w)*h>=1024*1024;
      // Retain Y only when the square-only grid saves more traffic than the extra upload.
      activity->keepLuma=backend=="d3d12" && overlap && budget>=2 && restore && !patchY && (experiment & X_WIENER);
      activity->rankIntra=backend=="d3d12" && overlap && (experiment & X_MRL) && lineOption("INK_X_MATRIX_MRL",0,0,1);
      if (overlap && !serial) {
        auto analyze=[&] {
#ifdef IPL_VK_BACKEND
          if (backend=="vulkan") front=analyzeVk(pixels,inputBytes,*activity);
          else
#endif
          front=analyzeD3d(backend,pixels,inputBytes,*activity);
          prepMs=msSince(prep);
        };
        analysis=(gpuQueue ? gpuQueue->submit(analyze) : async(launch::async,analyze)).share();
      } else
#ifdef IPL_VK_BACKEND
      if (backend == "vulkan") {
        ck(!rgbInput && !viewport && !cfl);
        front = analyzeVk(pixels, inputBytes, *activity);
      } else
#endif
      front = analyzeD3d(backend, pixels, inputBytes, *activity, rgbInput ? converted.data() : nullptr, viewport);
    }
  }
  if (!analysis.valid()) prepMs=msSince(prep);
  auto pipeStart=FrameClock::now();
  pipe.fitLines=pipe.screen>=6 && (lineOption("INK_TIES",0,0,1023)&256);
  if(pipe.mode)pipe.begin(pixels,q);
  if(pipe.screen>=6){
    if(!pipe.gpu)throw runtime_error(pipe.error);
    front.device=pipe.deviceName;
  }
  ck(!profileMode || !coarseCell);
  if (coarseCell) coarseWrap=makeCoarse(src,w,h,coarseCell,planeQ(0),guideGrid);
  const bool profile = Pic::envOn("INKPLANE_PROFILE");
  // AV2-style intra edge filter (EEF): opt-in on luma via profile 6 / header
  // version 16.  Default off keeps every existing stream byte-identical.
  const bool eef = Pic::envOn("INK_X_EEF");
  struct JobTime {
    double split, encode, recon, sampledFit, entropy;
    double start,rdEnd,waitAC,entropyStart,entropyEnd;
    size_t fits, fitSamples, pruned, flat, noise, gpuLookups, gpuCandidates, stepUsed;
    double rdCpu,acCpu,d3dWait,preWait;
    unsigned long long routed[28]{};
  };
  std::vector<JobTime> times(jobs.size());
#ifdef INK_STAGE_PROFILE
  StageSampler sampler(jobs.size());
#endif
  const int models=pipe.mode&&tileAC?lineOption("INK_MODELS",0,0,10):0;
  // Mode 6 is the original Y vote. Modes 8 and 9 add a fixed integer
  // predictor. Mode 9 also collects votes for U and V.
  const int model=intraMode==3 ? 9 : intraMode==4 ? 8 : 6;
  const int swift=intraMode>=2 && pipe.gpu ? (pipe.wide ? model : 1) : 0;
  auto priorDevice=swift>=8 && Pic::envOn("INK_GPU_CONTEXT")?&pipe:nullptr;
  const bool overlapVotes=swift && workers>1 && gpuQueue && !serial && Pic::envOn("INK_DEFER_VOTES");
  ck((models&3)!=3);
  const bool adaptive=tileAC && (precise || !Pic::envOn("INK_P2_NO_MIX"));
  vector<uint8_t> tileMix(jobs.size());
  vector<Pending<V>> codes(jobs.size());
  once_flag oncePipe;
  auto poolStart = FrameClock::now();
  auto encodeJob=[&](Job& job) {
    const bool luma = job.component == 0;
    const auto& r = job.rect;
    auto& time = times[&job-jobs.data()];
    time.start=msSince(poolStart);
    auto state=make_shared<Pic>(r.w,r.h,10,planeQ(job.component),flags,qm,true,V{},tools,luma ? (eef ? 6 : 5) : 0);
    Pic& p=*state;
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
                    (r.w+7)/8, (r.h+7)/8, luma && activity->rankIntra};
      if (!luma) { p.quantSearch = 1; p.extraRailSlope = false; }
      p.preset = preset;
      p.fastPartition = speed == 8 && preset!=1;
      if (p.fastPartition) {
        p.proposeRect = preset==2;
        if (!luma) p.quantSearch = 2;
      }
      if (backend == "cpu" && speed == 8) p.stepMode = 2;
      if (activity->lineBytes()!=0) {
        p.stepMode = 2;
        p.fineFrame = activity.get(); p.finePlane = job.component; p.gpuX = r.x; p.gpuY = r.y;
      }
    }
    p.screen=pipe.gpu?pipe.screen:0;
    if(pipe.gpu)p.ties=lineOption("INK_TIES",0,0,1023);
    if(p.screen==5)p.screen=guard?2:5;
    p.fastIntra=intraMode && (!guard || (p.screen && !luma) || p.screen>=3);
    p.fullLines=intraMode==3;
    if (p.fullLines && luma) p.sift16=lineOption("INK_SIFT_16",0,0,2);
    p.stepLift=luma && lift;
    p.lineBonus=bonus[job.component];
    p.deadZone=lineOption("INK_LINE_DZ",75,50,150);
    p.setExperiment(experiment);
    p.detailMode=luma && detail;
    p.kernelSearch=luma?kernelSearch:0;
    p.wideKernel=p.kernelSearch!=0;
    if (p.wideKernel || p.detailMode) p.io.p.resize(NCTX_R18+(p.wideKernel?9:2),2048);
    if (luma && coarseCell) {
      p.coarseGuide=&guideGrid; p.coarseX=r.x; p.coarseY=r.y;
      p.io.p.resize(NCTX_R18+11,2048);
    }
    p.lumaExperiment=luma && (experiment & X_NEW);
    p.boundaryMap=luma && (experiment & X_DEBLOCK);
    if (p.boundaryMap) p.lfEdges.assign(p.modeMap.size(),0);
    vector<uint16_t> localU;
    if (!luma && (experiment & X_BLOCK)) p.lumaQ3=&cflY[(&job-jobs.data()-nx*ny)%nC];
    if (cross && job.component==2) {
      localU=blockChroma420(recon.data(),w,h,r);
      p.chromaUQ3=&localU;
      p.io.p.resize(NCTX_R18+47,2048);
    }
    if (!luma && jointCfL) {p.jointCfL=true;p.io.p.resize(NCTX_R18+102,2048);}
    if (luma && lean) { p.leanMode=true; p.io.p.resize(NCTX_R18+192,2048); }
    if (mesh) { p.surfaceMode=mesh; p.io.p.resize(NCTX_R18+192,2048); }
    p.relaxPartition=lineOption("INK_X_PART",0,0,1)!=0;
    if (luma) p.greedyQuant=precise ? 3 : lineOption("INK_X_REVERSE_QUANT",0,0,3);
    if (luma && linked) {
      p.linkedFrame=recon.data(); p.linkedSource=src; p.linkedStride=w;
      p.linkedX=r.x; p.linkedY=r.y;
    }
    if (luma && profileMode) { p.macroProfile=true; p.io.p.resize(NCTX_R18+64,2048); }
    if (luma && qweight) {p.macroQWeight=true;p.io.p.resize(NCTX_R18+72,2048);}
    if (luma && sampled) {p.macroIDIF=true;p.io.p.resize(NCTX_R18+76,2048);}
    if (luma && lowWide) {p.macroLow=true;p.io.p.resize(NCTX_R18+79,2048);}
    if (luma && warpLuma) {p.macroWarp=true;p.warpSearch=warpLuma;p.io.p.resize(NCTX_R18+85,2048);}
    if (luma) p.railProject=project;
    if (luma) p.gridRd=lineOption("INK_X_GRID_RD",0,0,96);
    if (luma) p.msRd=lineOption("INK_X_MS_RD",0,0,224);
    if (luma) p.aqMode=lineOption("INK_X_AQ",1,1,5);
    p.regional=luma && lineOption("INK_X_REGIONAL",0,0,1);
    if (p.aqMode==5 || p.regional) {
      p.aqChromaStride=(w+1)/2;
      const size_t pos=2*(size_t(r.y/2)*p.aqChromaStride+r.x/2);
      p.aqChroma[0]=src+sourcePos(w,h,jobs[nx*ny],0)+pos;
      p.aqChroma[1]=src+sourcePos(w,h,jobs[nx*ny+nC],0)+pos;
    }
    if (luma) p.edgeRd=lineOption("INK_X_EDGE_RD",0,0,192);
    else {
      p.edgeRd=lineOption("INK_X_UV_EDGE_RD",0,0,192);
      p.edgeRdThreshold=24;
    }
    p.refineLine=lineOption("INK_X_REFINE",0,0,1)!=0;
    p.speedBudget=budget;
    p.fastPath=fastPath;
    p.scalarGuide=Pic::envOn("INK_P2_SCALAR");
    p.pruneMacro=quick && !Pic::envOn("INK_P2_FULL_MACRO");
    if (budget>=4) {
      p.trial=budget==4?2:1;
      p.proposeTemplate=false;
      if (budget==5) p.proposeRail=false;
    }
    if (p.speedBudget>=2) {
      p.rdMinLeaf=8;
      p.proposeRect=false;
    }
    if (p.speedBudget==3) {
      p.rdMinLeaf=luma?16:8;
      if (!luma) p.pixelRdoq=false;
    }
    p.rdLambdaQ8=luma ? lineOption("INK_X_LAMBDA_Y",48,16,240) : lineOption("INK_X_LAMBDA_UV",48,16,240);
    const int txSearch=lineOption("INK_X_TX",0,0,3);
    p.searchTx=(txSearch & 1)!=0;
    p.searchRailTx=(txSearch & 2)!=0;
    p.fastLast=pipe.mode && Pic::envOn("INK_EOB");
    p.io.tapeMode=pipe.mode && (tileAC || swift) && Pic::envOn("INK_TAPE") && !p.io.measureCost;
    if(p.io.tapeMode){
      p.io.fused=Pic::envOn("INK_FUSED");
      if(p.io.fused)ck(p.io.p.size()<=65536);
      p.io.tape.reserve(r.w*r.h/4);
    }
    p.io.sparseUndo=!p.io.tapeMode && pipe.mode && Pic::envOn("INK_UNDO") && !p.io.measureCost && q>=16;
    if(p.io.sparseUndo){
      ck(p.io.p.size()<=UINT16_MAX);
      p.io.undo.reserve(4096);
    }
    p.profile = profile;
    int stride = luma ? w : (w+1)/2;
    auto offset = sourcePos(w,h,job,0);
    auto t = FrameClock::now();
    static thread_local vector<int> sourceRows;
    if (quick) p.src.swap(sourceRows);
    p.inputPlane10((decorrelated.empty() ? src : decorrelated.data())+offset,stride);
    auto awaitD3d=FrameClock::now();
    if (luma && analysis.valid()) analysis.get();
    time.d3dWait=msSince(awaitD3d);
    if (!luma && p.fastIntra) {
      p.rdMinLeaf=(p.screen==4 || p.screen>=6)?32:16;
      p.proposeRail=false;
      p.lineBonus=-256;
    }
    if(!luma && (pipe.flags&256)){
      p.fastPath=true;
      p.speedBudget=5;
      p.proposeRail=false;
      p.route=256;
    }
    if (luma && pipe.mode){
      auto awaitPipe=FrameClock::now();
      call_once(oncePipe,[&]{pipe.end();pipe.pre.wall=msSince(pipeStart);});
      p.candidate=pipe.gpu?pipe.candidate:0;p.nativeFast=true;p.route=pipe.flags;
      time.preWait=msSince(awaitPipe);
      p.cautious=guard;
      p.faintGuard=Pic::envOn("INK_FAINT");
      p.cacheShape=Pic::envOn("INK_SHAPE_Q");
      p.wideMode=pipe.wide;p.spectral=pipe.bank;p.tables=&pipe.matrices;p.checkWide=pipe.mode==3;
      if(p.wideMode)ck(!(experiment&X_AQ));
      p.baseReverse=p.greedyQuant;p.baseLine=p.lineBonus;p.bank=pipe.picks;p.ox=r.x;p.oy=r.y;
      if (const auto* name=getenv("INK_PIPE_TRACE"))
        p.blockTrace.open(string(name)+"."+to_string(&job-jobs.data())+".csv");
    }
    if(p.screen>=6){
      p.lineBonus=-256;
      p.greedyQuant=0;
      p.proposeRail=false;
      p.rdMinLeaf=luma && p.screen==6?16:32;
      p.sift16=0;
      p.fastPartition=true;
      p.quantSearch=2;
    }
    const bool predictSigns=swift==9 || (swift>=6 && luma);
    if (predictSigns) {
      p.collectVotes=&p.captured;
      p.io.voteInput=&p.captured.input;
      p.captured.input.reserve(r.w*r.h/2);
    }
    time.split = msSince(t);
    double cpu0=pipe2::threadMs();
    t = FrameClock::now();
    {
#ifdef INK_STAGE_PROFILE
      ActiveJob active(sampler.jobs[&job-jobs.data()]);
#endif
      if (!luma || wavelet!=1) p.run();
      if(swift && !overlapVotes){
        ck(p.io.tapeMode && p.io.fused);
        if(predictSigns){
          Pic::prepareVotes(p.captured);
          pipe.vote(p.captured);
          p.routes[27]=p.captured.votes.size();
        }
        p.io.swift.init(p.io.p.size(),predictSigns,swift,job.component);
        p.io.writeSwift(p.captured,CX_SIGN,priorDevice);
      }
    }
    if (p.boundaryMap) { job.edgeW=p.W/4+1; job.edges=std::move(p.lfEdges); }
    time.encode = msSince(t);time.rdEnd=msSince(poolStart);
    time.rdCpu=pipe2::threadMs()-cpu0;
    copy_n(p.routes,28,time.routed);
    if (quick) p.src.swap(sourceRows);
    time.fits = p.stepFits; time.fitSamples = p.fitSamples; time.sampledFit = p.fitSampleMs;
    time.pruned = p.stepPruned; time.flat = p.flatLeaves; time.noise = p.noiseTrials;
    time.gpuLookups = p.fineLookups; time.gpuCandidates = p.fineCandidates;
    time.stepUsed = p.stepCounts[1] + p.stepCounts[4];
    t = FrameClock::now();
    if (overlapVotes) {
      // Release the guide immediately. The device queue never waits on tile
      // workers, and only the independent range writer consumes the vote.
      const int j=int(&job-jobs.data());
      if (!luma) job.compactQ=planeQ(job.component);
      auto readyAC=FrameClock::now();
      future<void> submitted;
      if(predictSigns){
        Pic::prepareVotes(p.captured);
        time.routed[27]=p.captured.votes.size();
        submitted=gpuQueue->submit([&pipe,state]{pipe.vote(state->captured);});
      }
      codes[j]=schedule([&,state,luma,predictSigns,readyAC,submitted=std::move(submitted)]() mutable {
        if(submitted.valid())submitted.get();
        auto begin=FrameClock::now();
        auto acCpu=pipe2::threadMs();
        time.waitAC=msSince(readyAC);time.entropyStart=msSince(poolStart);
        auto& io=state->io;
        io.swift.init(io.p.size(),predictSigns,swift,job.component);
        io.writeSwift(state->captured,CX_SIGN,priorDevice);
        time.acCpu=pipe2::threadMs()-acCpu;
        time.entropy=msSince(begin);time.entropyEnd=msSince(poolStart);
        return luma ? wrap(*state,nullptr,flags,io.b) : std::move(io.b);
      });
    } else if (tileAC) {
      // Replay committed syntax in parallel with dependent chroma prediction.
      // Emit the guide before transferring ownership to the replay worker.
      static_assert(!(flags&64),"Replay requires pre-filter pixels");
      if (reuse) p.outputPlane10(recon.data()+offset,stride);
      auto readyAC=FrameClock::now();
      auto recode=[&,luma,readyAC,tapeMode=p.io.tapeMode,tape=std::move(p.io.tape),base=std::move(p.io.b),q0=p.q,contexts=int(p.io.p.size()),
                   guide=p.lumaQ3,u=std::move(localU),pixels=reuse?std::move(p.rec):vector<int>{}]() mutable {
        const auto begin=FrameClock::now();
        auto acCpu=pipe2::threadMs();
        time.waitAC=msSince(readyAC);time.entropyStart=msSince(poolStart);
        Pic scan(r.w,r.h,10,q0,flags,qm,false,std::move(base),tools,luma ? (eef ? 6 : 5) : 0);
        scan.committed=pixels.empty()?nullptr:pixels.data();
        scan.setExperiment(experiment);
        scan.lumaExperiment=luma && (experiment & X_NEW);
        scan.lumaQ3=guide;
        scan.chromaUQ3=u.empty()?nullptr:&u;
        scan.jointCfL=!luma && jointCfL;
        scan.io.p.resize(contexts,2048);
        AC coded(true,{},contexts);
        coded.xSyntax=experiment;
        tileEntropy(coded,luma,models);
        // Price the same committed syntax both ways in a single replay.
        // Adaptation and output selection see no source pixels or quality scores.
        unique_ptr<ColorMix> mix;
        AC other(true,{},1);
        const bool useMix=adaptive && (!pricing || (pricing==1&&scan.io.b.size()<49152) ||
           (pricing==2&&scan.io.b.size()<8192) || (pricing==3&&luma) || (pricing==4&&luma&&scan.io.b.size()<24576));
        if (useMix) {
          mix=make_unique<ColorMix>(contexts);
          mix->vectorMix=!Pic::envOn("INK_P2_SCALAR");
          coded.mixAdjust=mix.get();
          coded.calibratedOut=&other;
        }
        scan.io.mirror=&coded;
        scan.io.tapeMode=tapeMode;scan.io.tape=std::move(tape);
        scan.run();
        if(tapeMode)ck(scan.io.cursor==scan.io.tape.size());
        coded.flushEnc();
        if (useMix) {
          other.flushEnc();
          if (other.b.size()<coded.b.size()) {
            coded.b.swap(other.b);
            tileMix[&job-jobs.data()]=1;
          }
        }
        time.acCpu=pipe2::threadMs()-acCpu;
        time.entropy=msSince(begin);time.entropyEnd=msSince(poolStart);
        return luma ? wrap(scan,nullptr,flags,coded.b) : std::move(coded.b);
      };
      const int j=int(&job-jobs.data());
      if (workers>1 && job.component!=2 && !serial)
        codes[j]=schedule(std::move(recode));
      else job.bitstream=recode();
      if (!luma) job.compactQ=planeQ(job.component);
    } else if (!luma && nC>1) {
      job.compactQ=planeQ(job.component);
      job.bitstream=std::move(p.io.b);
    } else if (!luma || wavelet!=1) job.bitstream=wrap(p,nullptr,flags,p.io.b);
    bool useWave=false;
    V waveRec;
    if (luma && wavelet) {
      const auto* here=(decorrelated.empty()?src:decorrelated.data())+offset;
      auto waveStream=liftTile(r.w,r.h,planeQ(0),here,stride,waveRec);
      useWave=(wavelet==1);
      if (!useWave) {
        const I we=p.multiLoss(0,0,r.w,r.h,[&](int x,int y) {
          return I(readSample(waveRec.data(),y*r.w+x)-readSample(here,y*stride+x));
        });
        useWave=p.rdObjective(we,8.*waveStream.size())<
                p.rdObjective(p.blockSse(0,0,r.w,r.h),8.*job.bitstream.size());
      }
      if (useWave) {
        job.bitstream=std::move(waveStream);
        fill(job.edges.begin(),job.edges.end(),0);
      }
    }
    if (!recon.empty() && !(tileAC && reuse)) {
      if (useWave) putPlane(recon,w,h,job,waveRec);
      else p.outputPlane10(recon.data()+offset,stride);
    }
    time.recon = msSince(t);
  };
  const int guide=(experiment & X_TILE) && nx*ny>1 ? lineOption("INK_X_SEAM_GUIDE",0,0,17) : 0;
  const bool last=experiment & X_SEAM_LAST;
  ck((!last || (guide && restore)) && (guide<2 || last) && (guide<4 || (experiment & X_DEBLOCK)));
  const int fw=restore ? lineOption("INK_X_FILTER_GRAD",0,0,128) : 0;
  const bool oriented=restore && (experiment & X_WIENER);
  V seams;
  FilterTable directional{};
  PatchFilter patch;
  double lumaMs=0, chromaMs=0, chromaLeadMs=0;
  const auto prepareLuma=[&] {
    const auto startY=FrameClock::now();
    if (guide && !last) seams=guidedSeams(recon,w,h,jobs,planeQ(0),src,{});
    reduceEdges(recon,w,h,jobs,planeQ(0),experiment & (guide ? ~X_TILE : ~0),workers);
    if (patchY) {
      if(pipe.mode && pipe.fit(recon.data(),fw)){
        solvePatch(pipe.sums,patch.coeff);
        if(pipe.mode==3){
          auto expected=patch.coeff;patch.fit(recon,src,w,h,fw,false);
          ck(expected==patch.coeff);
        }
      }else patch.fit(recon,src,w,h,fw,false);
    }
    else if (oriented) fitOrientedY(recon,src,w,h,directional,fw,nullptr,0,&front);
    lumaMs=msSince(startY);
  };
  Pending<void> lumaTask;
  if (cfl) {
    const auto off=size_t(2)*w*h;
    runJobs(jobs,workers,encodeJob,0,nx*ny);
    decorrelated.assign(src,src+size);
    cflPlanes(recon.data(),decorrelated.data()+off,w,h,cfl,gains,q,src+off);
    // Refit the GPU line proposals on the chroma signal the coder will actually see.
    analyzeD3d(backend,decorrelated.data(),size,*activity,nullptr,nullptr);
    runJobs(jobs,workers,encodeJob,nx*ny,2);
    cflPlanes(recon.data(),recon.data()+off,w,h,cfl,gains,0);
  } else if (experiment & X_BLOCK) {
    const int nY=nx*ny;
    const bool early=!serial && cross && !linked && nC>1 && nC<=nY && nY<=32 && (workers>=nY || (intraMode && workers>1));
    // Both grids are cut on 64-pixel boundaries, but they need not align.
    // The last contributing Y job snapshots the tile's pre-filter guide.
    vector<unsigned> needed(nC);
    vector<FrameClock::time_point> started(nC);
    vector<Pending<void>> pairs(nC);
    atomic<unsigned> ready{0};
    if (early) {
      for (int i=0;i<nC;++i) {
        const Rect uv=jobs[nY+i].rect;
        for (int j=0;j<nY;++j) {
          const Rect y=jobs[j].rect;
          if (y.x<2*(uv.x+uv.w) && y.x+y.w>2*uv.x && y.y<2*(uv.y+uv.h) && y.y+y.h>2*uv.y)
            needed[i]|=1u<<j;
        }
      }
      runJobs(jobs,workers,[&](Job& job) {
        encodeJob(job);
        const unsigned bit=1u<<(&job-jobs.data());
        const unsigned done=ready.fetch_or(bit)|bit;
        for (int i=0;i<nC;++i) if ((needed[i]&bit) && (done&needed[i])==needed[i]) {
          cflY[i]=blockLuma420(recon.data(),w,h,jobs[nY+i].rect);
          started[i]=FrameClock::now();
          pairs[i]=schedule([&,i] {
            encodeJob(jobs[nY+i]);
            encodeJob(jobs[nY+nC+i]);
          },intraMode!=0);
        }
      },0,nY);
    } else {
      runJobs(jobs,linked?1:workers,encodeJob,0,nY);
      for (int i=0;i<nC;++i) cflY[i]=blockLuma420(recon.data(),w,h,jobs[nY+i].rect);
    }
    // Chroma reads the immutable pre-filter guide, never the Y plane again.
    if (!serial && oriented && (workers>1 || analysis.valid()) && size_t(w)*h>=1024*1024)
      lumaTask=schedule(prepareLuma);
    const auto startUV=early ? *min_element(started.begin(),started.end()) : FrameClock::now();
    if (early) {
      chromaLeadMs=msSince(startUV);
      for (auto& pair:pairs) pair.get();
    } else if (cross) runChromaPairs(jobs,workers,nY,nC,encodeJob);
    else runJobs(jobs,workers,encodeJob,nY,2*nC);
    chromaMs=msSince(startUV);
  } else runJobs(jobs,workers,encodeJob);
  const auto joinStart=FrameClock::now();
  for (size_t j=0;j<codes.size();++j)
    if (codes[j].valid()) jobs[j].bitstream=codes[j].get();
  const double entropyJoin=msSince(joinStart);
  const double poolMs = msSince(poolStart);
#ifdef INK_STAGE_PROFILE
  sampler.finish();
#endif
  auto t = FrameClock::now();
  V stream=packFrame(w,h,nx,ny,jobs,0,detail,int(kernelSearch!=0),cross,linked,0,profileMode,qweight,0,0,sampled,lowWide,0,0,int(warpLuma!=0),jointCfL,uvGrid,lift);
  if (cfl && std::any_of(gains.begin(),gains.end(),[](uint8_t x){return x!=0;}))
    stream=packCfl(stream,gains,cfl);
  if (coarseCell) { append(coarseWrap,stream); stream=std::move(coarseWrap); }
  const auto filterStart=FrameClock::now();
  const bool overlapY=lumaTask.valid();
  if (overlapY) lumaTask.get(); else prepareLuma();
  const double joinMs=overlapY ? msSince(filterStart) : 0;
  if (guide && !last) stream=packSeams(stream,seams);
  if (restore) {
    const bool chromaOnly=oriented && !(experiment & X_MIX_BANK);
    auto table=preset==1 ? fitFilter<7>(recon,src,w,h,fw,chromaOnly) : fitFilter<21>(recon,src,w,h,fw,chromaOnly);
    if (preset==2)
      for (auto& plane:table) for (auto& row:plane) for (int& c:row) c=c*3/4;
    const YBank legacy=table[0];
    if (oriented) table[0]=directional[0];
    RUInfo ru;
    if (experiment & X_RU) {
      ru=fitRU(recon,src,w,h,table[0],planeQ(0),fw,experiment & X_MIX_BANK ? &legacy : nullptr);
    }
    if (writeRecon || last) recon=patchY ? patch.apply(recon,w,h,table,workers) : experiment & X_RU ? applyRU(recon,w,h,table,ru,experiment & X_MIX_BANK) : experiment & X_WIENER ? orientedRestore(recon,w,h,table,workers) : applyFilter(recon,w,h,table,workers);
    if (last) {
      V g;
      if (guide>=14) g=phaseGuard(recon,w,h,jobs,planeQ(0),src,{},guide==15,workers);
    else if (guide==10) g=guardGridLong(recon,w,h,jobs,planeQ(0),src,{});
    else if (guide>=4) g=guardGrid(recon,w,h,jobs,planeQ(0),src,{});
      if (guide==5 || guide==7 || guide==9) append(g,classOffset(recon,w,h,planeQ(0),src,{}));
      if ((guide==6 || guide==7)) append(g,guardContours(recon,w,h,jobs,planeQ(0),src,{}));
      if (guide==17) append(g,focusContours(recon,w,h,jobs,planeQ(0),src,{}));
    const auto payload=guide>=16 ? compactFine(recon,w,h,jobs,planeQ(0),src,{}) : guide>=12 ? selectedSeams(recon,w,h,jobs,planeQ(0),src,{},true,guide==13?28:8) :
        guide>=10 ? compactFine(recon,w,h,jobs,planeQ(0),src,{}) :
        guide>=8 ? compactSeams(recon,w,h,jobs,planeQ(0),src,{}) :
        guide>=2 ? selectedSeams(recon,w,h,jobs,planeQ(0),src,{},guide>=3) : finalSeams(recon,w,h,jobs,planeQ(0),src,{});
      append(g,payload);
      stream=packSeams(stream,g,guide>=14?guide-2:guide>=12?4:guide);
    }
    if (experiment & X_RU) stream=packRU(stream,ru);
    if (experiment) stream=packExperiment(std::move(stream),experiment,lean?4:mesh);
    stream=filterStream(stream,table,patchY?&patch:nullptr);
    if (quick) {
      ck(nx==ny && nx>=2 && uvGrid>=2 && guide==1 && !last);
      const bool mixed=adaptive && count(tileMix.begin(),tileMix.end(),1);
      // The relative header bit (always 0 before) carries luma profile 6 / v16
      // through the quick compact container, which strips luma tile headers.
      stream=compactPacket(stream,true,eef?1:0,nullptr,true,mixed?&tileMix:nullptr);
      if (tileAC && !mixed) stream[3]='K';
      int finish=ending;
      if(tile.period){
        tile.pack(stream);
        if(writeRecon)tile.apply(recon,true);
      }else if(finish!=3)stream.insert(stream.begin(),{'I','P','F','1',uint8_t(finish)});
      if(models)stream.insert(stream.begin(),{'I','P','E','1',uint8_t(models)});
      if(swift)stream.insert(stream.begin(),{'I','P','W','2',uint8_t(swift)});
      if (writeRecon) finishColor(recon,w,h,finish);
    } else if (budget>=4 && nx==4 && ny==4 && uvGrid==3) stream=compactHeader(stream);
  } else if (experiment) {
    ck(!(experiment & X_RU));
    stream=packExperiment(std::move(stream),experiment,lean?4:mesh);
  }
  const double filterMs=restore ? msSince(filterStart) : 0;
  const double coreMs=msSince(start)-inputMs;
  if (packet) *packet=std::move(stream); else saveFile(arg[7],stream);
  if (writeRecon) saveFile(arg[8], recon);
  const double outputMs = msSince(t), frameMs = msSince(start);
  const bool wide = residualAvx512();
  log << "{\"device\":" << std::quoted(front.device) << ",\"backend\":" << std::quoted(pipe.screen>=6?string("cuda"):backend)
            << ",\"preset\":" << preset << ",\"crf\":" << crf << ",\"q\":" << q
            << ",\"rate_ms\":" << rateMs << ",\"restoration_ms\":" << filterMs
            << ",\"process_cpu_ms\":" << processCpuMs()-cpuStart << ",\"batch_warm_ms\":" << batchWarmMs
            << ",\"dct\":" << std::quoted(rowDctName()) << ",\"simd\":" << std::quoted(wide ? "AVX-512" : "AVX2") << ",\"frame_ms\":" << frameMs
            << ",\"input_ms\":" << inputMs << ",\"core_ms\":" << coreMs << ",\"pool_workers\":" << (tileQueue?workers:0) << ",\"precision_guard\":" << int(precise) << ",\"pruned\":" << int(fastPath) << ",\"analysis_ms\":" << prepMs << ",\"init_ms\":" << front.init
            << ",\"upload_ms\":" << front.upload << ",\"kernel_ms\":" << front.kernel << ",\"wait_read_ms\":" << front.read
            << ",\"submit_ms\":" << front.submit << ",\"fence_ms\":" << front.wait << ",\"unpack_ms\":" << front.unpack
            << ",\"copy_in_gpu_ms\":" << front.copyIn << ",\"copy_out_gpu_ms\":" << front.copyOut
            << ",\"gpu_queue_wait_ms\":" << front.queueWait << ",\"coeff_ms\":" << front.coefficients << ",\"color_gpu_ms\":" << front.color
            << ",\"resize_x_gpu_ms\":" << front.horizontal << ",\"resize_y_pad_gpu_ms\":" << front.vertical
            << ",\"resize_gpu_ms\":" << front.horizontal+front.vertical
            << ",\"fine_gpu_ms\":" << front.fit << ",\"fine_read_bytes\":" << (activity ? activity->lineBytes() : 0)
            << ",\"rgb_input\":" << int(rgbInput) << ",\"cpu_rgb_split_ms\":" << splitRgbMs
            << ",\"read_bytes\":" << (!activity || backend == "cpu" ? 0 : activity->readBytes(rgbInput))
            << ",\"fit_pack_ms\":" << front.fitPack << ",\"oriented_gpu_ms\":" << front.orientedGpu << ",\"oriented_fence_ms\":" << front.orientedWait
            << ",\"intra_matrix_ms\":" << front.intraMatrix
            << ",\"oriented_upload_bytes\":" << front.fitUploadBytes << ",\"oriented_read_bytes\":" << front.fitReadBytes
            << ",\"luma_filter_ms\":" << lumaMs << ",\"chroma_ms\":" << chromaMs << ",\"luma_join_ms\":" << joinMs
            << ",\"chroma_lead_ms\":" << chromaLeadMs
            << ",\"entropy_join_ms\":" << entropyJoin << ",\"pool_ms\":" << poolMs << ",\"write_ms\":" << outputMs << ",\"jobs\":[";
  for (size_t i = 0; i < jobs.size(); ++i) {
    const auto& z = times[i];
    if (i) log << ',';
    log << "{\"plane\":" << jobs[i].component << ",\"split_ms\":" << z.split << ",\"encode_ms\":" << z.encode
              << ",\"entropy_ms\":" << z.entropy << ",\"pack_recon_ms\":" << z.recon << ",\"step_fits\":" << z.fits << ",\"step_skipped\":" << z.pruned
              << ",\"gpu_fit_lookups\":" << z.gpuLookups << ",\"gpu_candidates\":" << z.gpuCandidates
              << ",\"cpu_fits\":" << z.fits-z.gpuLookups << ",\"step_used\":" << z.stepUsed
              << ",\"flat_leaves\":" << z.flat << ",\"noise_shortcuts\":" << z.noise
              << ",\"rd_cpu\":"<<z.rdCpu<<",\"ac_cpu\":"<<z.acCpu<<",\"d3d_wait\":"<<z.d3dWait<<",\"pre_wait\":"<<z.preWait
              << ",\"timeline\":["<<z.start<<','<<z.rdEnd<<','<<z.waitAC<<','<<z.entropyStart<<','<<z.entropyEnd<<']'
              << ",\"fit_samples\":" << z.fitSamples << ",\"fit_sample_ms\":" << z.sampledFit << '}';
  }
  log << "]";
  if(pipe.mode){
    log<<",\"guarded\":"<<int(guard);
    log<<",\"period\":"<<tile.period<<",\"phase_bytes\":"<<(tile.period?tile.fields.size()+6:0);
    log<<",\"vote_kernel\":"<<pipe.signKernel<<",\"vote_wall\":"<<pipe.signWall<<",\"vote_bytes\":"<<pipe.signTransfer;
    log<<",\"context_bytes\":"<<pipe.priorBytes<<",\"context_kernel\":"<<pipe.priorMs;
    log<<",\"screen\":"<<pipe.screen<<",\"screen_ms\":"<<pipe.screenMs<<",\"trial_ms\":"<<pipe.trialMs<<",\"wide_ms\":"<<pipe.dct<<",\"wide_bytes\":"<<pipe.transfer<<",\"ending\":"<<ending<<",\"hh\":"<<double(detailSum)/max(countDetail,1)<<",\"cuda\":"<<int(pipe.gpu!=nullptr)<<",\"failure\":"<<quoted(pipe.error)<<",\"rank_hash\":"<<pipe.fingerprint<<",\"route\":[";
    for(int k=0;k<28;++k){
      unsigned long long n=0;
      for(auto& tm:times)n+=tm.routed[k];
      log<<(k?",":"")<<n;
    }
    log<<"]";
    for(auto p:{&pipe.pre,&pipe.post})log<<(p==&pipe.pre?",\"prior\":[":",\"covariance\":[")
       <<p->init<<','<<p->stage<<','<<p->h2d<<','<<p->kernel<<','<<p->reduce<<','<<p->d2h<<','<<p->sync<<','<<p->wall<<']';
  }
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
