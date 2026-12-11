  // Charged lossless re-expression of already chosen quantized coefficients.
  // Reverse diagonal groups skip empty 2x2/4x4 neighborhoods; significance,
  // level and sign use already-decoded axial neighbors. No source is consulted.
  bool groupMacro=false;
  int groupedCoeffs(AC& code,int bw,int bh,int g,int* co,const int* qs) const {
    const int cls=groupMacro?2:(max(bw,bh)>8?1:0),base=code.tailBase+384*cls;
    const int side=max(bw,bh)>8?4:2,gw=bw/side,gh=bh/side,ng=gw*gh;
    array<uint8_t,64> order{},occ{},localN{};
    int ng0=0;
    for (int diagonal=0;diagonal<gw+gh-1;++diagonal)
      for (int j=max(0,diagonal-gw+1);j<=min(gh-1,diagonal);++j)
        order[ng0++]=uint8_t(j*gw+diagonal-j);
    ck(ng0==ng && ng<=64);
    if (code.enc) for (int j=0;j<bh;++j) for (int i=0;i<bw;++i)
      localN[(j/side)*gw+i/side]+=uint8_t(co[j*bw+i]!=0);
    else fill_n(co,bw*bh,0);
    int end=0;
    if (code.enc) for (int p=ng-1;p>=0;--p) if (localN[order[p]]) { end=p+1; break; }
    code.bucket=B_CBP;
    if (!code.bit(base+3*sizeCls(max(bw,bh))+g,end!=0)) return 0;
    code.bucket=B_EOB;
    int nmax=0; while ((1<<nmax)<ng) ++nmax;
    int top=0;
    while (top<nmax && code.bit(base+12+6*int(bw!=bh)+top,end>=(2<<top))) ++top;
    end=(1<<top)+(top<nmax?code.fixed(base+24,top,end):0);
    ck(end<=ng);
    uint8_t mag[32*32]{};
    int8_t sign[32*32]{};
    static constexpr int order2[]={0,1,2,3};
    const auto* order4=scanOf(4);
    for (int p=end-1;p>=0;--p) {
      const int tile=order[p],gx=tile%gw,gy=tile/gw;
      const int e=gx+1<gw?occ[tile+1]:0,s=gy+1<gh?occ[tile+gw]:0;
      const int se=gx+1<gw && gy+1<gh?occ[tile+gw+1]:0;
      const int ring=min(3,gx+gy),axial=!(gx&&gy);
      code.bucket=B_SIG;
      if (p!=end-1 && !code.bit(base+32+8*ring+4*axial+e+s+se,localN[tile]!=0)) continue;
      occ[tile]=1;
      int any=0;
      for (int j=side*side-1;j>=0;--j) {
        const int pos=side==4?order4[j]:order2[j];
        const int x=gx*side+pos%side,y=gy*side+pos/side,idx=y*bw+x;
        const int a=code.enc?abs(co[idx]):0;
        const int r=x+1<bw?mag[idx+1]:0,d=y+1<bh?mag[idx+bw]:0;
        const int diag=x+1<bw && y+1<bh?mag[idx+bw+1]:0;
        const int f=x+y,band=f==0?0:f<=2?1:f<=5?2:f<=11?3:4;
        const int near=min(5,r+d+(diag!=0)),hot=min(3,(r+d+diag+1)/2);
        const int spatial=2*int(x==0 || y==0)+int(e+s>0);
        code.bucket=B_SIG;
        if ((j || any) && !code.bit(base+64+24*band+6*spatial+near,a!=0)) continue;
        code.bucket=B_LEVEL;
        int v=1,lc=base+184+3*(4*band+hot);
        while (v<=3 && code.bit(lc+v-1,a>v)) ++v;
        if (v==4) {
          const int value=code.enc?a-3:0;
          int k=0;
          while (code.bit(base+244+8*hot+min(7,k),value>=(2<<k))) ck(++k<=21);
          int lo=0;
          code.bucket=B_LOW;
          for (int b=k-1;b>=0;--b) lo=2*lo+code.bit(base+276+16*int(band<=1)+min(15,k-1-b),(value>>b)&1);
          v=3+(1<<k)+lo;
        }
        const int rs=x+1<bw?sign[idx+1]:0,ds=y+1<bh?sign[idx+bw]:0;
        code.bucket=B_SIGN;
        const int neg=code.bit(base+312+12*band+rs+1+3*(ds+1),co[idx]<0);
        mag[idx]=uint8_t(min(v,5)); sign[idx]=int8_t(neg?-1:1);
        co[idx]=signedLevel(v,neg,qs[idx]); ++any;
      }
    }
    return 1;
  }
