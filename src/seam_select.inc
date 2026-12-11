// Actual tile joins only. Code a locally selected strength for each boundary
// sample. The independently decoded mask is bounded by the tile geometry.
// Missing edges are not invented and no source pixels are stored in the mask.
static V selectedSeams(V& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* ref,const V& packed,bool entropy=false,int rateWeight=0) {
  size_t total=0,pos=0;
  for (const auto& j:jobs) if (!j.component) total+=(j.rect.x?j.rect.h:0)+(j.rect.y?j.rect.w:0);
  V control((total+3)/4,0);
  if (control.empty()) {ck(packed.empty());return {};}
  unique_ptr<AC> flags;
  if (entropy) flags=make_unique<AC>(ref!=nullptr,packed,168);
  if (!ref && !entropy) {
    uLongf n=uLongf(control.size()),used=uLongf(packed.size());
    ck(uncompress2(control.data(),&n,packed.data(),&used)==Z_OK && n==control.size() && used==packed.size());
  }
  const int weight[6]={1,3,8,-8,-3,-1};
  for (int axis=0;axis<2;++axis) {
    const auto copy=raw;
    const int step=axis?w:1,limit=axis?h:w;
    for (const auto& j:jobs) if (!j.component && (axis?j.rect.y:j.rect.x)>0) {
      const auto r=j.rect;
      const int k=axis?r.y:r.x,end=axis?r.w:r.h;
      int prev=0;
      for (int u=0;u<end;++u,++pos) {
        if (k<3 || k+2>=limit) continue;
        const int y=r.y+(axis?0:u),x=r.x+(axis?u:0),p=y*w+x;
        int a[6],s[6];
        for (int i=0;i<6;++i) a[i]=readSample(copy.data(),p+(i-3)*step);
        const int jump=a[3]-a[2],g0=a[2]-a[1],g1=a[4]-a[3];
        const int cap=clamp(q+20,54,196);
        if (abs(jump)<3 || abs(jump)>cap || max(abs(g0),abs(g1))>cap/2) {prev=0;continue;}
        // Local slope estimate from within each tile. Preserve the sign of
        // the reconstructed step; never extrapolate the curve across a corner.
        const int sl=rnd(2*(g0+g1)+(a[1]-a[0])+(a[5]-a[4]),6);
        const int adjust[4]={0,rnd(jump,6),rnd(jump,3),clamp(rnd(jump-sl,2),-abs(jump)/2,abs(jump)/2)};
        int mode=0;
        const int aJump=abs(jump),flank=max(abs(g0),abs(g1));
        const int j=aJump<5?0:aJump<8?1:aJump<16?2:aJump<32?3:aJump<64?4:5;
        const int e=4*flank<aJump?0:2*flank<aJump?1:(jump<0)==(sl<0)?2:3;
        const int c0=12*e+2*j+int(prev!=0)+48*axis,c1=96+6*e+j,c2=120+2*(6*e+j)+(prev==2);
        const auto bitCost=[&](int ctx,bool b) {
          const int p=flags->p[ctx]; return 12.0-std::log2(double(b?4096-p:p));
        };
        const double empty=rateWeight ? bitCost(c0,false) : 0.0;
        const auto delta=[&](int g,int i){return clamp(a[i]+rnd(g*weight[i],8),0,1023)-a[i];};
        if (ref) {
          for (int i=0;i<6;++i) s[i]=readSample(ref,p+(i-3)*step);
          const int edge=s[3]-s[2],err=jump-edge;
          I best=0;
          for (int v=1;v<=3;++v) {
            int g=adjust[v];
            const int e=delta(g,3)-delta(g,2);
            if (!g || (abs(edge)>=24 && I(edge)*e<0 && abs(jump+e)<abs(edge))) continue;
            I score=I(q)*q/1024+I(e)*(e+2*err)*(abs(edge)<=8 ? 16 : 6);
            for (int i=0;i<6;++i) {int d=delta(g,i);score+=I(d)*(d+2*(a[i]-s[i]));}
            if (rateWeight) {
              const double delta=bitCost(c0,true)+bitCost(c1,v==3)+(v==3?0.0:bitCost(c2,v==2))-empty;
              score+=I(std::lround(delta*q*q*rateWeight/256.0));
            }
            if (score<best) {best=score;mode=v;}
          }
          if (!entropy) control[pos/4]|=uint8_t(mode<<(2*(pos%4)));
        } else if (!entropy) mode=(control[pos/4]>>(2*(pos%4)))&3;
        if (flags) {
          const int u=flags->bit(c0,mode!=0);
          if (!u) mode=0;
          else if (flags->bit(c1,mode==3)) mode=3;
          else mode=1+flags->bit(c2,mode==2);
          prev=mode;
        }
        if (mode) for (int i=0;i<6;++i) {
          const int at=p+(i-3)*step,v=a[i]+delta(adjust[mode],i);
          raw[2*at]=uint8_t(v);raw[2*at+1]=uint8_t(v>>8);
        }
      }
    }
  }
  ck(pos==total);
  if (!ref) return {};
  if (flags) {flags->flushEnc();return std::move(flags->b);}
  uLongf n=compressBound(uLong(control.size())); V out(n);
  ck(compress2(out.data(),&n,control.data(),uLong(control.size()),3)==Z_OK);
  out.resize(n); return out;
}
