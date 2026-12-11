  // A 64x64 coarse predictor and at most sixteen charged, fine-resolution
  // residual patches. Encoder compares actual arithmetic branches to skip.
  // The core remains causal; postfilters must not enter predictor references.
  bool detailMode=false;
  void macroDetail(int x,int y) {
    constexpr int n=16,nn=n*n;
    const int* steps=cachedSteps(n,n,0);
    const auto* scan=scanOf(n);
    NtFamilyScope family(io.ntTrace,ntDetail);
    for (int i=0;i<64;i+=n) for (int j=0;j<64;j+=n) {
      const int bx=x+j,by=y+i;
      int co[nn]{},err[nn]{},dst[nn]{},any=0;
      const int ctx=nbrCtx(bx,by);
      NtCoeffScope ledger(io.ntTrace,n,n,0,nn);
      if (enc) {
        I se=0;
        for (int v=0;v<n;++v) for (int u=0;u<n;++u) {
          const int idx=(by+v)*W+bx+u;
          const int z=src[idx]-rec[idx]; err[v*n+u]=z; se+=I(z)*z;
        }
        if (se*64 >= I(q)*q*nn) fwdTx(n,n,0,err,co,steps);
        if (std::any_of(co,co+nn,[](int v){return v!=0;})) {
          AC::Checkpoint checkpoint;
          checkpoint.save(io);
          const double rate=io.rdBits();
          codeCoeffs(n,n,ctx,dst,steps,scan);
          const double skip=rdObjective(se,io.rdBits()-rate);
          checkpoint.restore(io);
          any=codeCoeffs(n,n,ctx,co,steps,scan);
          invTx(n,n,0,co,dst);
          I after=0;
          for (int v=0;v<n;++v) for (int u=0;u<n;++u) {
            const int idx=(by+v)*W+bx+u;
            const int e=src[idx]-clampi(rec[idx]+dst[v*n+u],0,mx);
            after+=I(e)*e;
          }
          if (rdObjective(after,io.rdBits()-rate)>=skip) {
            checkpoint.restore(io);
            fill_n(co,nn,0);
            any=codeCoeffs(n,n,ctx,co,steps,scan);
          }
        } else any=codeCoeffs(n,n,ctx,co,steps,scan);
      } else {
        any=codeCoeffs(n,n,ctx,co,steps,scan);
        if (any) invTx(n,n,0,co,dst);
      }
      ledger.nonempty(any);
      if (!any) continue;
      for (int v=0;v<n;++v) for (int u=0;u<n;++u) {
        const int idx=(by+v)*W+bx+u;
        rec[idx]=clampi(rec[idx]+dst[v*n+u],0,mx);
      }
      for (int v=0;v<n;v+=4) for (int u=0;u<n;u+=4) {
        const auto idx=mapIdx(W,bx+u,by+v);
        nz[idx]=1;
        if (!lfEdges.empty()) lfEdges[idx]|=uint8_t((!u&&j?4:0)|(!v&&i?8:0));
      }
    }
  }
