  // The predictor must still be legal on the reconstructed tile boundary.
  const pipe2::Pick* bank=nullptr;
  const pipe2::WideBank* spectral=nullptr;
  const pipe2::Matrices* tables=nullptr;
  bool fastIntra=false,fullLines=false;
  int screen=0,sift16=0,candidate=0,ties=0;
  bool cheapTrial(int x,int y,int bw,int bh)const{
    if(candidate<2 || (candidate>=5 && candidate!=9) || bw!=bh || bw>32)return false;
    auto p=hint(x,y,bw);
    return p && p->certain && (candidate>=3 || p->span<=2*q);
  }
  int wideMode=0;
  bool cautious=false,cacheShape=false;
  array<vector<int>,16> shapeQuant;
  int wideIndex(int x,int y)const{return (oy+y)/64*60+(ox+x)/64;}
  bool probeShape(int x,int y,int m,double normal){
    if(wideMode<2)return true;
    const bool conservative=wideMode==2||wideMode==4;
    auto& rd=spectral->meta[wideIndex(x,y)].rd;
    unsigned best=min(min(rd[0],rd[1]),min(rd[2],rd[3]));
    // Higher rates are only estimates, not lower bounds.
    bool keep=rd[m]<=best*(conservative?1.55:1.20)+double(q)*q;
    keep&=16.*rd[m]<normal*(conservative?2.0:1.45)+double(q)*q*16;
    if(candidate==6 && !cautious && keep && rd[m]>best*1.18+double(q)*q && rd[m]*16.>normal){
      keep=false;++routes[22];
    }
    if(!keep)++routes[17];
    return keep;
  }
  int baseReverse=0,baseLine=0;
  int route=0,ox=0,oy=0;
  mutable unsigned long long routes[28]{};
  bool faintGuard=false;
  ofstream blockTrace;
  const pipe2::Pick* hint(int x,int y,int n)const{
    if(!bank||n<8||n>64||x+n>w||y+n>h)return nullptr;
    return bank+pipe2::slot(ox+x,oy+y,n);
  }
  void tuneRegion(int x,int y,int base){
    auto p=hint(x,y,64);
    if(screen>=6){
      if(p)++routes[p->cls];
      if(ties&(8|256)){
        bool edge=p && (p->cls==2 || p->cls==3) && p->span>q;
        lineBonus=edge?-6:-256;
        searchStepCarry=edge && p->nearTie && (ties&8);
        proposeRail=edge && (ties&8);
      }
      if(ties&32){
        int g=p?p->cls:4;
        static const int scale[]={48,38,56,48,45};
        rdLambdaQ8=base*scale[g]/48;
        deadZone=g==3?78:90;
        msRd=g==1?128:g==2?112:g==3?48:0;
        edgeRd=g==3?24:g==2?12:0;
      }
      return;
    }
    if(p)++routes[p->cls];
    if((route&64) && bank){
      bool line=p&&(p->cls==2||p->cls==3);
      bool textured=p&&p->cls==4;
      bool nearFlat=!p||p->cls<2;
      lineBonus=line?-6:textured?baseLine:-256;
      proposeRail=!nearFlat;
      searchStepCarry=line&&p->nearTie;
      greedyQuant=nearFlat?baseReverse:line?2:0;
      if(p&&p->cls==0)greedyQuant=baseReverse;
      if(line)++routes[12];
    }
    if((route&512) && bank){
      bool detail=p&&(p->cls==2||p->cls==3);
      greedyQuant=p&&p->cls==0?baseReverse:0;
      proposeRail=detail;
      fastPath=detail;
      speedBudget=!p||p->cls<2?4:5;
      lineBonus=detail?-10:-256;
      if(detail)++routes[13];
    }
    if((route&2048)&&bank){
      bool micro=!p||p->cls==0;
      bool line=p&&(p->cls==2||p->cls==3);
      bool random=p&&p->cls==4;
      proposeRail=line || (random&&!p->nearTie) || micro;
      greedyQuant=micro?baseReverse:line?1:0;
      fastPath=!micro&&(!line||!p->nearTie);
      speedBudget=fastPath?5:4;
      lineBonus=line?baseLine:random?-48:-256;
      if(fastPath)++routes[13];
    }
    if((route&8192)&&bank){
      bool micro=!p||p->cls==0;
      bool line=p&&(p->cls==2||p->cls==3);
      // Spend the full reverse-quant budget on thin lines and near solids.
      // Use directional guidance on edges, avoid linked proposals on noise.
      greedyQuant=micro||line?baseReverse:0;
      fastPath=!micro && !line;
      speedBudget=fastPath?5:4;
      proposeRail=!p||p->cls!=4||!p->nearTie;
      lineBonus=line?baseLine:-32;
      if(fastPath)++routes[13];
    }
    if(faintGuard && p && p->cls!=0 && p->span<=2*q && p->cls!=4){
      greedyQuant=baseReverse;
      lineBonus=baseLine;
      proposeRail=true;
      searchStepCarry=p->cls==2;
      ++routes[23];
    }
    if(!(route&16))return;
    int group=p?p->cls:3;
    bool edge=group==2||group==3;
    rdLambdaQ8=group==1?base*4/5:group==2?base*7/6:base;
    lineBonus=edge?-1:group<2?-256:-16;
    searchStepCarry=edge;
    proposeRail=group!=0;
    deadZone=group==3?78:90;
    msRd=edge?(group==3?48:112):group==0?0:128;
    edgeRd=edge?(group==3?24:12):0;
  }
  int partitionHint(int x,int y,int n){
    if(cautious || !(route&458752) || (n!=16&&n!=32))return 0;
    const auto* p=hint(x,y,n);
    if(!p || !p->cls || p->span<=q/3)return 0;
    ++routes[24];
    bool edge=p->cls==2||p->cls==3;
    if((route&131072) && p->split==2 && p->span>2*q && (!edge || n==32)){
      ++routes[26];return 2;
    }
    if(!(route&65536))return 0;
    if((p->split==1 || ((route&262144)&&p->split==3)) &&
       (!edge || (n==16&&p->split==1&&p->span<=2*q&&!p->nearTie))){
      ++routes[25];return 1;
    }
    ++routes[27];return 0;
  }
  bool earlyLeaf(int x,int y,int n,double cost){
    auto p=hint(x,y,n);
    if(!p||!(route&8))return false;
    if(route&1024 && (p->cls<2||p->nearTie))return false;
    int div=p->cls<2?9:p->cls==4?17:40;
    if(cost<=double(n*n)*q*q/div){++routes[9];return true;}
    return false;
  }
  bool skipWide(int x,int y,double bits,double cost){
    auto p=hint(x,y,64);
    if(!p||!(route&4))return false;
    if(route&1024 && (p->cls<2||p->nearTie))return false;
    bool ok=(p->cls==3&&bits>220)||(bits<32&&cost<q*double(q)*20)||
       (p->cls==4&&bits>400&&p->span>4*q);
    if(ok)++routes[10];
    return ok;
  }
  bool skipMrl(int x,int y,int n){
    auto p=hint(x,y,n);
    if(!p||!(route&2))return false;
    bool skip=p->cls<2 || (p->cls==4&&p->nearTie&&!p->win);
    if(route&1024 && !p->cls)skip=false;
    if(skip)++routes[8];
    return skip;
  }
