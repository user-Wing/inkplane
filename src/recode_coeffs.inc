// No source raster supplied. Mode 3 picks one whole frame packet on charged
// bytes among unchanged, binary specialists, and specialists+Rice. Metadata,
// luma decisions, chroma bitstreams and reconstructed samples are unchanged.
static void recodeCoeffs(char** a) {
  const int workers=stoi(a[0]),mode=stoi(a[1]);
  ck(mode>=1 && mode<=39);
  const V before=loadFile(a[2]);
  V after;
  InkLayout format{}; V icc;
  // Modes 26-39 start from fixed-count P1. Modes 29-34 also accept tiled P2.
  // Modes 32-39 can additionally read previous cascade, ranked and template layouts.
  if (mode>=26) {
    const bool skip=!strcmp(a[4],"-");
    auto recon=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,1,1,mode-25,3,skip);
    if (!skip) saveFile(a[4],recon);
  } else if (mode==25) {
    const bool skip=!strcmp(a[4],"-");
    auto recon=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,1,1,1,0,skip);
    if (!skip) saveFile(a[4],recon);
  } else if (mode==22 || mode==23) {
    saveFile(a[4],decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,0,1,0,mode-21));
  } else if (mode==24) {
    V best=before,rec;
    for (int extra=0;extra<=3;++extra) for (int s=0;s<=2;++s) {
      rec=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,s,extra);
      if (after.size()<best.size()) best=std::move(after);
    }
    for (int st=1;st<=2;++st) for (int e=0;e<=1;++e) for (int c=0;c<=1;++c) {
      rec=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,0,e,c,st);
      if (after.size()<best.size()) best=std::move(after);
    }
    saveFile(a[4],rec);after=std::move(best);
  } else if (mode>=18 && mode<=20) {
    saveFile(a[4],decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,0,1,mode-17));
  } else if (mode==21) {
    V best=before,rec;
    for (int extra=0;extra<=3;++extra) for (int s=0;s<=2;++s) {
      rec=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,s,extra);
      if (after.size()<best.size()) best=std::move(after);
    }
    for (int c=1;c<=3;++c) for (int e=0;e<=1;++e) for (int s=0;s<=1;++s) {
      rec=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,s,e,c);
      if (after.size()<best.size()) best=std::move(after);
    }
    saveFile(a[4],rec);after=std::move(best);
  } else if (mode==16) {
    saveFile(a[4],decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,3,1));
  } else if (mode>=12 && mode<=14) {
    saveFile(a[4],decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,0,mode-11));
  } else if (mode==15 || mode==17) {
    V best=before,rec;
    for (int extra=0;extra<=3;++extra) for (int s=0;s<=(mode==17?3:2);++s) {
      rec=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,s,extra);
      if (after.size()<best.size()) best=std::move(after);
    }
    saveFile(a[4],rec);after=std::move(best);
  } else if (mode==9 || mode==10) {
    saveFile(a[4],decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,mode-8));
  } else if (mode==11) {
    V best=before,rec;
    for (int s=0;s<=2;++s) for (int m=1;m<=2;++m) {
      rec=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,m,true,s);
      if (after.size()<best.size()) best=std::move(after);
    }
    saveFile(a[4],rec);after=std::move(best);
  } else if (mode<3 || mode==4 || mode==6 || mode==8) {
    const int method=mode==4 || mode==8 ? 3 : mode==6 ? 1 : mode;
    V unchanged=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,method,mode>=6);
    saveFile(a[4],unchanged);
  } else {
    V best=before, rec;
    for (int j=0;j<(mode==7?2:1);++j) for (int m=1;m<=(mode>=5?3:2);++m) {
      rec=decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,m,j!=0);
      if (after.size()<best.size()) best=std::move(after);
    }
    saveFile(a[4],rec); after=std::move(best);
  }
  saveFile(a[3],after);
}

// Recode the same P1 packet in bounded groups. Consume in mode order so ties
// always keep the original packet or the earliest winning mode.
static void recodeP1S(char** a) {
  const int workers=stoi(a[0]);
  ck(workers>=1 && workers<=4);
  const V before=loadFile(a[1]);
  V best;
  auto trial=[&](int mode) {
    InkLayout format{}; V icc,after;
    decodeFrame(before,1,format,icc,nullptr,0,&after,nullptr,1,true,1,1,mode-25,3,true);
    ck(!after.empty());
    return after;
  };
  for (int first=26;first<=33;first+=workers) {
    vector<future<V>> group;
    for (int mode=first;mode<min(first+workers,34);++mode)
      group.push_back(async(mode==first ? launch::deferred : launch::async,trial,mode));
    for (auto& task:group) {
      V after=task.get();
      if (after.size()<(best.empty()?before.size():best.size())) best=std::move(after);
    }
  }
  saveFile(a[2],best.empty()?before:best);
}

// Mode 34 is the continuation model. The full P2-TC preset picks the
// shortest ordinary packet first, then compares compact headers against 34.
// Fast presets charge compact bytes to all candidates, keeping the first tie.
static void recodeCompact(char** a,const string& command) {
  const int workers=stoi(a[0]);
  const V before=loadFile(a[1]);
  const bool full=command=="recode-p2-tc";
  vector<RecodeTarget> targets;
  for (int mode=full?29:33;mode<=34;++mode) targets.push_back({mode-25});
  if (command=="recode-p1-fast") {
    targets.push_back({36-25});
    targets.push_back({39-25});
  }
  InkLayout layout{}; V icc;
  decodeFrame(before,workers,layout,icc,nullptr,0,&targets[0].packet,nullptr,1,true,1,1,targets[0].cdf,3,true,&targets);
  const V* ordinary=&before;
  for (const auto& t:targets) {
    ck(!t.packet.empty());
    if (full && t.cdf<9 && t.packet.size()<ordinary->size()) ordinary=&t.packet;
  }
  V best=compactHeader(*ordinary);
  for (const auto& t:targets) if (!full || t.cdf==9) {
    V candidate=compactHeader(t.packet);
    if (candidate.size()<best.size()) best=std::move(candidate);
  }
  saveFile(a[2],best);
}
