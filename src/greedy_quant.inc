  // Large-block reverse level closure: scalar proposal using frozen binary
  // prices and causal neighbours. Proposal is replayed with actual entropy
  // and clipped native pixels; no new decoder decisions or syntax.
  int greedyQuant=0;
  bool reverseProposal(int bw,int bh,int g,const int* qs,const I* target,const uint16_t* scan,
                       const int* nearest,int* result,int scale=1) const {
    if (!(flags & F_REVERSE_COEFF) || rangeTail()) return false;
    const int n=bw*bh,s=sizeCls(max(bw,bh)),shift=(flags & F_NEAR_COEFF)?1:2;
    int last=n-1;
    while (last>=0 && !nearest[scan[last]]) --last;
    if (last<1) return false;
    static const auto costs=[] {
      array<float,4096> values{};
      for (int i=1;i<4096;++i) values[i]=float(12.0-std::log2(double(i)));
      return values;
    }();
    const auto price=[&](int context,bool bit) { const unsigned p=io.p[context];return costs[bit?4096-p:p]; };
    const auto eob=[&](int k) {
      const int maxGroup=4+2*s-(bw!=bh);
      int group=0; float bits=price(cxCbp(g,s),true)-price(cxCbp(g,s),false);
      for (;group<maxGroup;++group) {
        const bool more=k+1>=(2<<group);
        bits+=price(eobPrefix(s,g)+group,more);
        if (!more) break;
      }
      if (group<maxGroup) for (int i=0;i<group;++i) bits+=price(eobLow(s)+i,((k+1)>>(group-1-i))&1);
      return bits;
    };
    uint8_t level[1024]{};
    std::fill_n(result,n,0);
    bool started=false,changed=false;
    const float lambda=float(double(q)*q*rdLambdaQ8/(256.0*scale));
    for (int k=last;k>=0;--k) {
      const int p=scan[k],u=p%bw,v=p/bw,diag=u+v;
      const int b=diag<=3?diag:diag<=5?4:diag<=8?5:diag<=12?6:7;
      const int base=CX_REV_BASE+((s>=2?8:0)+b)*15;
      const int near=(u+shift<bw?level[p+shift]:0)+(v+shift<bh?level[p+shift*bw]:0)+
          (u+1<bw&&v+1<bh?level[p+bw+1]:0);
      const int ctx=modeledResidual()?modeledBase(u,v,bw,bh,b,[&](int i){return int(level[i]);}) :
          !started?finalLevelCtx(k,n,s,base):base+3*min(4,near);
      const int m=abs(nearest[p]);
      if (!m) continue;
      const float mag=float(abs(target[p]))/IPC1_NORM;
      const float overhead=started?price(ctx,true)-price(ctx,false):eob(k);
      const float sign=price(cxSign(p),target[p]<0);
      const auto score=[&](int l) {
        float bits=overhead+sign+price(ctx+1,l>1);
        if (l>=2) bits+=price(ctx+2,l>2);
        if (l>2) {
          const int band=min(5,b),a=l-2;
          int lg=0;
          for (int r=a;r>1;r>>=1) bits+=price(cxLevel(band,lg++),true);
          bits+=price(cxLevel(band,lg),false);
          for (int j=0;j<lg;++j) bits+=price(cxLow(band)+j,(a>>(lg-1-j))&1);
        }
        const float x=float(l)*qs[p];
        return (x-2*mag)*x+lambda*bits;
      };
      int l=m; float value=score(l);
      if (l>1) {const float trial=score(l-1);if (trial<value) {--l;value=trial;}}
      if (value>0) l=0;
      started=started || l;
      level[p]=uint8_t(min(modeledResidual()?5:3,l));
      result[p]=nearest[p]<0?-l:l; changed=changed || result[p]!=nearest[p];
    }
    return changed;
  }
