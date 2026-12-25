// Optional source-selected postfilter over 32-pixel segments on actual tile
// joins. Each segment has 0/weak/medium/strong in two packed bits, not an
// uncounted sidecar. Prior reconstruction is immutable within one direction.
static V packSeams(const V& core,const V& control,int guide=1) {
  ck(guide>=1 && guide<=15);
  V out{'I','S','F',uint8_t(guide<10?'0'+guide:'A'+guide-10)};
  putLE(out,uint32_t(control.size()),4);
  append(out,control); append(out,core);
  return out;
}
static V unpackSeams(const V& payload,V& control) {
  ck(payload.size()>=8);
  const size_t n=getLE(payload,4,4);
  ck(n<=payload.size()-8 && n>0);
  control.assign(payload.begin()+8,payload.begin()+8+n);
  return V(payload.begin()+8+n,payload.end());
}
template<class Buffer>
static V guidedSeams(Buffer& raw,int w,int h,const vector<Job>& jobs,int q,const uint8_t* orig,const V& controls) {
  V chosen;
  size_t pos=0;
  for (int axis=0;axis<2;++axis) {
    // Same-axis tile joins are 64 pixels apart or more. Each segment snapshots
    // its own six-pixel strip in v before writing, so the strips never overlap.
    const int step=axis?w:1;
    for (const auto& job:jobs) if (!job.component && (axis?job.rect.y:job.rect.x)>0) {
      const auto r=job.rect;
      const int end=axis?r.w:r.h, line=axis?r.y:r.x, size=axis?h:w;
      for (int a=0;a<end;a+=32) {
        const int n=min(32,end-a);
        int v[32][6]{},gradient[32]{},center[32]{};
        size_t idx[32]{};
        for (int b=0;b<n;++b) {
          const int x=r.x+(axis?a+b:0),y=r.y+(axis?0:a+b);
          idx[b]=size_t(y)*w+x;
          if (line<3 || line+2>=size) continue;
          for (int j=-3;j<=2;++j) v[b][j+3]=readSample(&raw[0],int(idx[b])+j*step);
          const int* s=v[b];
          const int gap=s[3]-s[2], sl=s[2]-s[1],sr=s[4]-s[3];
          const int local=max({abs(sl),abs(sr),abs(s[1]-s[0]),abs(s[5]-s[4])});
          const int nrm=gap-rnd(sl+sr,2);
          const int threshold=clamp(q*2/3+16,32,91);
          if (abs(gap)<=threshold && 3*local<=2*threshold && abs(nrm)>=max(4,local)) {
            gradient[b]=nrm;
            center[b]=gap;
          }
        }
        const auto adjust=[&](int b,int z,int s) {
          const int g=gradient[b], jump=center[b];
          if (!g || !s) return 0;
          // Do not reverse the recon edge; a shallow slope continues through
          // the seam rather than turning into a new stripe.
          const int d=std::clamp(rnd(I(g)*(s+1),8),-abs(jump)/2,abs(jump)/2);
          const int level=z==2 || z==3 ? d : z==1 || z==4 ? rnd(d,2) : rnd(d,4);
          return z<3?level:-level;
        };
        int strength=0;
        if (orig) {
          // Include native gradient error and a real-bit penalty. A strong
          // original edge is never improved in score by decreasing contrast.
          I best=0;
          for (int s=1;s<=3;++s) {
            I score=I(q)*q/60;
            for (int b=0;b<n;++b) if (gradient[b]) {
              const auto* p=v[b];
              int target[6];
              for (int z=0;z<6;++z) target[z]=readSample(orig,int(idx[b])+(z-3)*step);
              for (int z=0;z<6;++z) {
                const int t=adjust(b,z,s);
                score+=I(t)*(t+2*(p[z]-target[z]));
              }
              const int g=target[3]-target[2], delta=adjust(b,3,s)-adjust(b,2,s);
              const int err=p[3]-p[2]-g;
              score+=I(delta)*(delta+2*err)*(abs(g)<=8 ? 3 : abs(g)>=48 ? 5 : 1);
              if (abs(g)>=48 && I(g)*delta<0) score+=I(8)*abs(g)*abs(delta);
            }
            if (score<best) { best=score; strength=s; }
          }
          if (pos%4==0) chosen.push_back(0);
          chosen.back()|=uint8_t(strength<<(2*(pos%4)));
        } else {
          ck(pos/4<controls.size());
          strength=(controls[pos/4]>>(2*(pos%4)))&3;
        }
        if (strength) for (int b=0;b<n;++b) if (gradient[b]) for (int z=0;z<6;++z) {
          const auto j=int(idx[b])+(z-3)*step;
          const int r=clamp(v[b][z]+adjust(b,z,strength),0,1023);
          raw[2*j]=uint8_t(r); raw[2*j+1]=uint8_t(r>>8);
        }
        ++pos;
      }
    }
  }
  if (!orig) ck((pos+3)/4==controls.size());
  return chosen;
}
