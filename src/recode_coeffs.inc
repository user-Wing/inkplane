// No source raster supplied. Mode 3 picks one whole frame packet on charged
// bytes among unchanged, binary specialists, and specialists+Rice. Metadata,
// luma decisions, chroma bitstreams and reconstructed samples are unchanged.
static void recodeCoeffs(char** a) {
  const int workers=stoi(a[0]),mode=stoi(a[1]);
  ck(mode>=1 && mode<=33);
  const V before=loadFile(a[2]);
  V after;
  InkLayout format{}; V icc;
  // Modes 26-33 start from fixed-count P1. Modes 29-33 also accept tiled P2.
  // Modes 32-33 can additionally read previous cascade, ranked and template layouts.
  if (mode>=26) {
    saveFile(a[4],decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,1,1,mode-25,3));
  } else if (mode==25) {
    saveFile(a[4],decodeFrame(before,workers,format,icc,nullptr,0,&after,nullptr,1,true,1,1,1));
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
