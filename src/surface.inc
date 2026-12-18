  // A sparse mesh of shared corner samples. Four-by-four groups represent
  // 512x512 or 256x256 pixels. Only the currently visited 64x64 cell is
  // committed, so unfinished right and bottom neighbours stay inaccessible.
  int surfaceMode=0,surfacePitch=0,surfaceWidth=0;
  vector<uint8_t> surfaceCells;
  vector<int> surfaceNodes;
  int surfaceValue(int x,int y) const {
    const int s=surfacePitch,i=x/s,j=y/s,dx=2*(x%s)+1,dy=2*(y%s)+1;
    const int k=j*(surfaceWidth+1)+i;
    const auto mix=[&](int n) {return (2*s-dx)*surfaceNodes[n]+dx*surfaceNodes[n+1];};
    return ((2*s-dy)*mix(k)+dy*mix(k+surfaceWidth+1)+2*s*s)/(4*s*s);
  }
  int planSurface() {
    const int s=surfacePitch=surfaceMode==1 ? 128 : 64;
    const int nx=surfaceWidth=(w+s-1)/s,ny=(h+s-1)/s,stride=nx+1;
    const int step=1,top=1023/step;
    surfaceCells.assign(nx*ny,0);
    surfaceNodes.assign(stride*(ny+1),0);
    int used=0;
    if (enc) {
      for (int j=0;j<=ny;++j) for (int i=0;i<=nx;++i) {
        int sum=0,count=0;
        for (int y=max(0,min(j*s,h)-8);y<min(h,j*s+8);++y)
          for (int x=max(0,min(i*s,w)-8);x<min(w,i*s+8);++x) {
            sum+=src[size_t(y)*W+x];++count;
          }
        surfaceNodes[j*stride+i]=min(top,(sum+count*step/2)/(count*step))*step;
      }
      for (int j=0;j<ny;++j) for (int i=0;i<nx;++i) {
        const int xe=min(w,(i+1)*s),ye=min(h,(j+1)*s);
        if (xe!=(i+1)*s || ye!=(j+1)*s) continue;
        const int limit=clampi((q+8)/8,2,12);
        I se=0;
        int peak=0;
        for (int y=j*s;y<ye && peak<=limit;++y) for (int x=i*s;x<xe;++x) {
          const int d=src[size_t(y)*W+x]-surfaceValue(x,y);
          peak=max(peak,abs(d));
          if (peak>limit) break;
          se+=d*d;
        }
        // Reject isolated narrow features as well as excessive mean error.
        const int rms=clampi(q/4,8,23);
        if (peak<=limit && 256*se<=I(rms)*rms*s*s) {
          surfaceCells[j*nx+i]=1;++used;
        }
      }
    }
    return used;
  }
  void startSurface() {
    const int used=planSurface(),s=surfacePitch,nx=surfaceWidth,ny=(h+s-1)/s,stride=nx+1;
    const int step=1,top=1023;
    const int cx=NCTX_R18+128;
    io.bucket=B_GEOM;
    if (!io.bit(cx,used>=4 && 20*used>=nx*ny)) {surfaceCells.clear();return;}
    vector<uint8_t> need(surfaceNodes.size(),0);
    for (int j=0;j<ny;j+=4) for (int i=0;i<nx;i+=4) {
      const int xe=min(i+4,nx),ye=min(j+4,ny);
      int n=0;
      if (enc) for (int b=j;b<ye;++b) for (int a=i;a<xe;++a) n+=surfaceCells[b*nx+a];
      if (!io.bit(cx+1,n!=0)) continue;
      const int all=io.bit(cx+2,n==(xe-i)*(ye-j));
      for (int b=j;b<ye;++b) for (int a=i;a<xe;++a) {
        const int p=b*nx+a,k=b*stride+a;
        const int near=(a>i && surfaceCells[p-1])+(b>j && surfaceCells[p-nx]);
        if (!(surfaceCells[p]=uint8_t(all || io.bit(cx+3+near,surfaceCells[p])))) continue;
        ck((a+1)*s<=w && (b+1)*s<=h);
        need[k]=need[k+1]=need[k+stride]=need[k+stride+1]=1;
      }
    }
    int previous=512/step;
    for (int j=0;j<=ny;++j) for (int i=0;i<=nx;++i) {
      const int k=j*stride+i;
      if (!need[k]) continue;
      const bool left=i && need[k-1],up=j && need[k-stride];
      const int a=left?surfaceNodes[k-1]/step:previous,b=up?surfaceNodes[k-stride]/step:previous;
      int pred=left?a:b;
      if (left && up) pred=need[k-1-stride]?a+b-surfaceNodes[k-1-stride]/step:(a+b+1)/2;
      else if (left && i>=2 && need[k-2]) pred=2*a-surfaceNodes[k-2]/step;
      else if (up && j>=2 && need[k-2*stride]) pred=2*b-surfaceNodes[k-2*stride]/step;
      pred=clampi(pred,0,top);
      const int delta=enc?surfaceNodes[k]/step-pred:0;
      const int code=1+2*abs(delta)-(delta<0);
      const int base=cx+8+12*(int(left)+int(up));
      int depth=0;
      while (depth<10 && io.bit(base+depth,code>=(2<<depth))) ++depth;
      const int z=(1<<depth)+io.fixed(cx+48,depth,code)-1;
      previous=pred+((z&1)?-(z+1)/2:z/2);
      ck(previous>=0 && previous<=top);
      surfaceNodes[k]=previous*step;
    }
  }
  bool emitSurface(int x,int y) {
    if (surfaceCells.empty() || x>=w || y>=h ||
        !surfaceCells[(y/surfacePitch)*surfaceWidth+x/surfacePitch]) return false;
    for (int j=0;j<64;++j) for (int i=0;i<64;++i)
      rec[size_t(y+j)*W+x+i]=surfaceValue(x+i,y+j);
    leafHistory(x,y,64,64,M_DC);
    return true;
  }
