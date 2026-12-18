  // Region delta-Q (analogous to ALT_Q, not an AVM segment map). At most
  // two adaptive bits per 64x64 SB. Only luma; decoder reads no source stats.
  vector<uint8_t> aqMap;
  int aqMode=0, aqChromaStride=0;
  int rateMode=0,aqOverride=-1;
  vector<uint8_t> reduced;
  ofstream allocation;
  // Source decisions only. Every quantizer choice goes through aqSignal.
  void rateBlock(int x,int y,int base,int lambda,bool deltaQ) {
    const int pos=(y/64)*(W/64)+x/64;
    const int hint=reduced.empty()?0:reduced[pos];
    int crossings=0,bright=0,corners=0,strong=0;
    I xx=0,yy=0,xy=0;
    for(int j=1;j<64;j+=2)for(int i=1;i<64;i+=2){
      int k=(y+j)*W+x+i,a=src[k]-src[k-1],b=src[k]-src[k-W];
      xx+=a*a;yy+=b*b;xy+=a*b;
      crossings+=abs(a-src[k-W]+src[k-W-1])>=12;
      strong+=max(abs(a),abs(b))>=32;
      bright+=src[k]>=900;
      corners+=min(abs(a),abs(b))>=18;
    }
    const bool coherent=xx+yy && (double(xx-yy)*(xx-yy)+4.*xy*xy)>.57*double(xx+yy)*(xx+yy);
    const bool text=(strong>30 && corners>=5) || crossings>30 || (bright>120 && strong>12);
    const bool line=strong>=8 && (coherent || group==3);
    const bool sweep=group!=0 && strong<8 && (coherent || (hint&1)) && crossings<4;
    const bool mismatch=!reduced.empty() && ((hint&2)!=0)!=(strong>=8);
    const bool protect=text || line || mismatch;
    if(protect) {
      edgeRd=text?40:32;msRd=text?48:72;
      rdLambdaQ8=lambda*(rateMode==2?42:48)/48;
      if(text)lineBonus=-18;
    }else if(sweep) {
      edgeRd=0;msRd=152;rdLambdaQ8=lambda*(rateMode==2?66:56)/48;
    }else if(group==1) {
      rdLambdaQ8=lambda*40/48;msRd=108;edgeRd=0;
    }
    if(mismatch || (hint&4)) { searchTx=searchRailTx=true;extraRailSlope=true; }
    else { searchTx=searchRailTx=false;extraRailSlope=false; }
    int choice=0;double gain=0;
    if(deltaQ && group!=0) {
      const int proposed=(text || (line&&rateMode>=4))?1:sweep?2:0;
      if(rateMode>=5 && proposed && (rateMode!=6 || mismatch || text)) {
        // Both quantized trees start at the identical uncommitted 64x64 state.
        auto t=make_unique<Trials>();auto& entry=t->entry;auto& win=t->winner;
        entry.p=win.p=this;
        entry.snapshot(x,y,64,true);
        double start=io.rdBits(),best=HUGE_VAL;
        for(int cand:{0,proposed}) {
          if(cand)entry.restore(x,y,64);
          aqOverride=cand;setAq(x,y,base);
          macroTrial(x,y);
          const double cost=blockSse(x,y,64)+double(base)*base*rdLambdaQ8*(io.rdBits()-start)/256;
          if(cost<best){
            if(cand)gain=best-cost;
            best=cost;choice=cand;
            win.snapshot(x,y,64,true,entry.state.pos/8);
          }
        }
        win.restore(x,y,64);aqMap[pos]=uint8_t(choice);
      } else {
        choice=rateMode>=5?0:proposed;aqOverride=choice;setAq(x,y,base);
        macroTrial(x,y);
      }
      aqOverride=-1;
    } else {
      if(deltaQ){aqOverride=0;setAq(x,y,base);aqOverride=-1;}
      macroTrial(x,y);
    }
    if(q!=base){q=base;for(auto& z:quantMatrices)z.clear();}
    if(allocation.is_open())allocation<<x<<','<<y<<','<<group<<','<<hint<<','<<text<<','<<line<<','<<sweep<<','<<mismatch<<','<<rdLambdaQ8<<','<<choice<<','<<gain<<'\n';
  }
  const uint8_t* aqChroma[2]{};
  int aqUvMean(int plane,int x,int y) const {
    const auto* p=aqChroma[plane]+2*(size_t(y)*aqChromaStride+x);
    const auto* b=p+2*aqChromaStride;
    return (p[0]+256*p[1]+p[2]+256*p[3]+b[0]+256*b[1]+b[2]+256*b[3]+2)/4;
  }
  int aqClass(int x,int y,int base) const {
    const int cw=min(w,x+64),ch=min(h,y+64);
    if (aqMode>=4) {
      // Like AVM variance AQ, measure local subblocks before classifying a
      // region. Neighboring 4x4 means distinguish contours from fine noise.
      int mean[16*16]{}, uv[2][16*16]{}, n=0, noise=0, edge=0, colorEdge=0;
      const int cols=(cw-x)/4, rows=(ch-y)/4;
      for (int j=0;j<rows;++j) for (int i=0;i<cols;++i) {
        int s=0, ss=0;
        for (int v=0;v<4;++v) for (int u=0;u<4;++u) {
          const int z=src[size_t(y+4*j+v)*W+x+4*i+u];
          s+=z; ss+=z*z;
        }
        const int k=j*16+i, m=mean[k]=(s+8)/16;
        const int grad=max(i?abs(m-mean[k-1]):0,j?abs(m-mean[k-16]):0);
        int color=0;
        if (aqMode==5) for (int p=0;p<2;++p) {
          const int z=uv[p][k]=aqUvMean(p,x/2+2*i,y/2+2*j);
          color=max({color,i?abs(z-uv[p][k-1]):0,j?abs(z-uv[p][k-16]):0});
        }
        edge+=grad>=40;
        colorEdge+=color>=16 && (grad>=12 || color>=24);
        noise+=grad<=12 && color<=8 && 16*ss-s*s>=16*16*16;
        ++n;
      }
      if (n && (edge*8>=n || colorEdge*12>=n)) return 1;
      if (n && edge*30<n && colorEdge*32<n && noise*3>=n) return 2;
      return 0;
    }
    int n=0,flat=0,texture=0,coherent=0,sharp=0,dark=0;
    I sum=0,sq=0;
    for (int j=y+1;j+1<ch;j+=2) for (int i=x+1;i+1<cw;i+=2) {
      const size_t k=size_t(j)*W+i;
      const int z=src[k],a=src[k+1]-z,b=src[k+W]-z,c=z-src[k-1],d=z-src[k-W];
      const int g=max({abs(a),abs(b),abs(c),abs(d)});
      const int lap=abs(a-c)+abs(b-d);
      flat+=g<max(5,base/18);
      texture+=lap>max(20,base/4) && g>max(13,base/8);
      coherent+=((abs(a)>2*abs(b) && abs(a)>2*abs(d)) || (abs(b)>2*abs(a) && abs(b)>2*abs(c))) && g>=24;
      sharp+=g>=48;
      dark+=z<192;
      sum+=z;sq+=I(z)*z;++n;
    }
    if (!n) return 0;
    if (aqMode==1) {
      const I variance=n*sq-sum*sum;
      if (flat*4>=3*n && dark*2>=n && variance<I(n)*n*36*36) return 1;
      if (texture*3>n && !(coherent*2>n)) return 2;
    } else if (aqMode==2) {
      if ((coherent*8>=n && sharp*11>=n) || (dark*4>=3*n && flat*5>=4*n)) return 1;
      if ((texture*3>=n && coherent*6<n) || (flat*7>=6*n && sharp*36<=n && dark*3<n)) return 2;
    } else if (aqMode==3) {
      // In very smooth regions (small absolute differences), prevent contours
      // and DC steps. Coarsen unaligned residual near texture and keep sharp
      // dominant contours at nominal Q.
      if (flat*3>=2*n && sharp*20<n) return 1;
      if (texture*4>n && coherent*4<n) return 2;
    }
    return 0;
  }
  int aqSignal(int x,int y,int base) {
    const int cols=W/64,pos=(y/64)*cols+x/64;
    const int l=x?aqMap[pos-1]:0,t=y?aqMap[pos-cols]:0;
    const int g=(l!=0)+(t!=0)+3*int(l && l==t), c=enc ? (aqOverride>=0?aqOverride:aqClass(x,y,base)) : 0;
    const auto cls=ntTagged(io.ntTrace,ntAq,[&]{
      io.bucket=B_MODE;
      if (!io.bit(CX_R10_AQ+g,c!=0)) return 0;
      return 1+io.bit(CX_R10_AQ+6+g,c==2);
    });
    aqMap[pos]=uint8_t(cls);
    return cls;
  }
  void setAq(int x,int y,int base) {
    const int cls=aqSignal(x,y,base);
    const int a=cls==1 ? 82 : cls==2 ? 124 : 100;
    const int deltaQ=max(1,rnd(I(base)*a,100));
    if (deltaQ!=q) {
      q=deltaQ;
      for (auto& s:quantMatrices) s.clear();
    }
  }
