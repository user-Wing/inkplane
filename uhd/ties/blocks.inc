// Encoder-only. Re-evaluate full resolution samples at each 64x64 root.
  int blockTools=0, group=0;
  int poolPolicy=0,altPolicy=0,detailSearch=0,mrlTop=0;
  ofstream routes;
  // Reconstructed error and bits share a single objective across both trials.
  template<class State,class Emit> void alternateTree(int x,int y,double rate,double& score,State& entry,State& winner,Emit altEmit) {
    if(!altPolicy || group==0 || (altPolicy==4 && group!=3))return;
    int line=lineBonus,edge=edgeRd,ms=msRd,grid=gridRd,lambda=rdLambdaQ8;
    bool carry=searchStepCarry,rail=proposeRail,tx=searchTx;
    entry.restore(x,y,64);
    if(altPolicy==1 || altPolicy==4) {lineBonus=-256;proposeRail=false;}
    if(altPolicy==2) {lineBonus=0;searchStepCarry=true;searchTx=group==3;}
    if(altPolicy==3 || altPolicy==4) {
      edgeRd=0;gridRd=0;msRd=144;rdLambdaQ8=lambda*5/4;
    }
    if(altPolicy==5) {
      edgeRd=56;msRd=0;rdLambdaQ8=lambda*3/4;
    }
    io.bucket=B_MODE;
    // The caller supplies the exact false branch, including its selector.
    altEmit(false,16,0);
    lineBonus=line;edgeRd=edge;msRd=ms;gridRd=grid;rdLambdaQ8=lambda;
    searchStepCarry=carry;proposeRail=rail;searchTx=tx;
    const double alt=rdObjective(blockSse(x,y,64),io.rdBits()-rate);
    if(routes.is_open())routes<<x<<','<<y<<','<<group<<','<<score<<','<<alt<<','<<(alt<score)<<'\n';
    if(alt<score){score=alt;winner.snapshot(x,y,64,true,entry.state.pos/8);}
  }
  ofstream groups;
  int classify(int x,int y) const {
    I xx=0,yy=0,xy=0;
    int lo=1023,hi=0,sharp=0,ridge=0,noise=0;
    for(int j=y+1;j<y+63;++j) for(int i=x+1;i<x+63;++i) {
      const int k=j*W+i,z=src[k],a=z-src[k-1],b=z-src[k-W];
      lo=min(lo,z);hi=max(hi,z);
      xx+=a*a;yy+=b*b;xy+=a*b;
      sharp+=max(abs(a),abs(b))>=20;
      ridge+=(a>=15 && z-src[k+1]>=15)||(a<=-15 && z-src[k+1]<=-15)||
             (b>=15 && z-src[k+W]>=15)||(b<=-15 && z-src[k+W]<=-15);
      noise+=abs(a-src[k-W]+src[k-W-1])>=6;
    }
    if(hi-lo<7) return 0;
    if(sharp<4 && noise<110) return 1;
    if(ridge>=4) return 3;
    if(sharp>=4 && (double(xx-yy)*(xx-yy)+4.*xy*xy)>.36*(xx+yy)*(xx+yy)) return 2;
    return 4;
  }
  void chooseBlock(int x,int y,int base,int bonus) {
    group=classify(x,y);
    const bool edge=group==2 || group==3;
    if(blockTools&1) {
      lineBonus=edge ? -1 : group<2 ? -256 : bonus;
      if ((blockTools&32) && edge) lineBonus=group==3?-14:-6;
      searchStepCarry=edge;
      proposeRail=group!=0;
    }
    if((blockTools&2) && lumaExperiment) {
      const int weights[]={48,38,56,48,45};
      rdLambdaQ8=weights[group]*base/48;
      edgeRd=edge?40:0;
      msRd=group==1?96:0;
      deadZone=group==3?78:90;
    }
    if (lumaExperiment) {
      if (blockTools&64) {searchStepCarry=group>=2;lineBonus=group>=2?0:-256;}
      if (blockTools&128) {
        const int bias[]={-256,-256,-6,-22,-48};
        lineBonus=bias[group]; searchStepCarry=edge;
      }
      if (blockTools&256) {
        const int weight[]={54,44,44,56,64};
        rdLambdaQ8=base*weight[group]/48;
        msRd=group==1?136:group==4?72:0;
        edgeRd=group==2?48:group==3?20:0;
      }
      if (blockTools&1024) {
        extraRailSlope=edge; searchRailTx=group==3; searchTx=group==3 || group==4;
      }
      if (blockTools&2048) {
        extraRailSlope=group>=2;wideRailSlope=group==3;
      }
      if (blockTools&8192) {
        if (group==3) {edgeRd=0;gridRd=32;msRd=66;}
        else gridRd=0;
      }
    }
    if (lumaExperiment && poolPolicy) {
      // Resolve dense parallel strokes separately from isolated thin ridges.
      int changes=0,high=0;
      for(int j=1;j<64;j+=2)for(int i=1;i<64;i+=2){
        const int p=(y+j)*W+x+i;
        int a=src[p]-src[p-1],b=src[p]-src[p-W];
        changes+=abs(a-src[p-W]+src[p-W-1])>5;
        high+=max(abs(a),abs(b))>=q/2;
      }
      bool text=group==3 && (high>50 || changes>=60);
      bool noise=group==4 && changes>46;
      const int pool[]={0,128,156,104,144,128,192,88};
      msRd=pool[poolPolicy];edgeRd=0;
      if(group==0)msRd=0;
      if(poolPolicy==2 && edge){msRd=text?48:112;edgeRd=text?24:12;}
      if(poolPolicy==3){msRd=group==1?184:noise?80:144;edgeRd=edge?20:0;}
      if(poolPolicy==4){lineBonus=text?-34:edge?-8:-256;gridRd=text?32:0;}
      if(poolPolicy==5){rdLambdaQ8=base*(noise?64:text?40:group==1?38:48)/48;msRd=edge?96:160;}
      if(poolPolicy==6){msRd=text?72:noise?136:192;edgeRd=text?32:0;}
      if(poolPolicy==7){lineBonus=group==2?0:text?-22:-256;msRd=group==1?80:144;}
      if(detailSearch&8) {
        searchTx=text;searchRailTx=text;
        extraRailSlope=group==2 || text;
      }
      if(detailSearch&16){
        lineBonus=text?-256:edge?-4:-256;
        proposeRail=!noise && group>=2;
      }
    }
    if(groups.is_open()) groups<<x<<','<<y<<','<<group<<','<<rdLambdaQ8<<','<<lineBonus<<','<<edgeRd<<','<<msRd<<'\n';
  }
  template<class Test> void spectralTrial(int n,const uint16_t* zz,int* co,int* prop,Test test) {
    int last=n-1;
    while(last>0 && !co[zz[last]]) --last;
    if(last<4) return;
    const bool guard=group==2 || group==3;
    int e=0;
    for(int i=last/2;i<=last;i++) e+=min(64,abs(co[zz[i]]));
    if (blockTools&512) {
      // Test complete EOB alternatives with inverse reconstruction and live entropy state.
      const int cutoff=guard ? 3 : 1;
      for(int div:{8,4,2}) {
        copy_n(co,n,prop);
        for(int j=last;j>last-last/div && j>cutoff;--j) {
          if(abs(prop[zz[j]])>1+(group<2 || group==4)) break;
          prop[zz[j]]=0;
        }
        test(prop);
      }
    }
    const int span=guard || e>16 ? 1 : 3;
    for(int skip=1;skip<=span;skip+=2) {
      copy_n(co,n,prop);
      for(int i=last,k=0;i>0 && k<skip;--i) {
        int& v=prop[zz[i]];
        if(abs(v)>1) break;
        if(v) { v=0; ++k; }
      }
      test(prop);
    }
  }
