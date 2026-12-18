  // The secondary tree can revisit a leaf reached through another partition.
  // Only direction scores are pure functions of source and reconstructed edges.
  struct RankMemo {
    ExtraRefs refs;
    array<ExtraRank,8> order;
    int step,cls;
    bool tied;
  };
  vector<RankMemo> ranks;
  vector<int> slots;
  int inherit=0;
  bool expandTies=false,expand=false;
  I lookups=0,revisited=0,identical=0,masked=0,ambiguous=0,contested=0,expanded=0;
  size_t peak=0;
  void clearRanks(){
    if(!inherit)return;
    slots.assign(4096,-1);
    ranks.clear();
  }
  array<ExtraRank,8> directionRanks(const ExtraRefs& r) {
    expand=false;
    if(!inherit || slots.empty())return extraDirShortlist(r);
    ++lookups;
    const int index=(((sizeCls(r.h)*4+sizeCls(r.w))*16+(r.y&63)/4)*16+(r.x&63)/4);
    ck(index>=0 && index<int(slots.size()));
    int& slot=slots[index];
    bool keep[extraDirs]{};
    bool restrictSearch=false;
    if(slot>=0) {
      auto& a=ranks[slot];
      const auto& p=a.refs;
      if(p.x==r.x && p.y==r.y && p.w==r.w && p.h==r.h) {
        ++revisited;
        if(a.step==q && a.cls==group && !memcmp(p.a,r.a,sizeof(p.a))) {
          ++identical;expand=a.tied;
          return a.order;
        }
        // On a different boundary, use the order only to propose directions.
        // Leave text, ties, and weak margins to the original search.
        const auto& b=a.order;
        if(inherit==2 && group!=3 && a.step==q && !a.tied &&
           b[1].arg>=0 && b[1].score*40>b[0].score*41) {
          for(auto t:b)if(t.arg>=0){
            int lo=t.arg-t.arg%11;
            for(int k=max(lo,t.arg-1);k<=min(lo+10,t.arg+1);++k)keep[k]=true;
            keep[lo+5]=true;
          }
          ++masked;restrictSearch=true;
        }else ++ambiguous;
      }
    }else{
      slot=int(ranks.size());ranks.emplace_back();
      peak=max(peak,ranks.size());
    }
    auto list=extraDirShortlist(r,restrictSearch?keep:nullptr);
    ranks[slot]={r,list,q,group,expand};
    return list;
  }
  void reportRanks(){
    if(!inherit && !expandTies)return;
    ofstream s("inherit.csv");
    s<<"lookups,revisited,identical,masked,ambiguous,tied,expanded,peak,bytes\n";
    s<<lookups<<','<<revisited<<','<<identical<<','<<masked<<','<<ambiguous<<','
     <<contested<<','<<expanded<<','<<peak<<','<<ranks.capacity()*sizeof(RankMemo)+slots.capacity()*sizeof(int)<<'\n';
  }
