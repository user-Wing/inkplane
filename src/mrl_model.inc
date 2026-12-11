  bool extraMrlGroupOK(int id) const {
    if (id>=extraDirsLegacy) return (experiment & X_NEARDIR)!=0;
    const bool blend=id<2*int(sizeof(extraSlopes)/sizeof(*extraSlopes));
    return blend ? !(experiment & X_FARONLY) : !(experiment & X_IBPONLY);
  }

  struct MrlPeer { int id=-1, n=0, state=0; };
  MrlPeer extraMrlPeer(const ExtraRefs& refs) const {
    if (railModeMap.empty()) return {};
    auto candidate=[&](int x,int y) {
      const int a=int(railModeMap[mapIdx(W,x,y)])-64;
      return a>=0 && a<extraDirs && extraMrlGroupOK(a) && extraDirAllowed(refs,extraDirOf(a)) ? a : -1;
    };
    // x,y >= 4 by syntax guard. Use existing transactional rail word storage;
    // values 1..36 still have precisely their old RAIL meaning.
    const int t=candidate(refs.x,refs.y-4),l=candidate(refs.x-4,refs.y);
    return {t>=0 ? t : l,int(t>=0)+int(l>=0),t>=0 && l>=0 ? 1+int(t==l) : 0};
  }

  int mrlModelCode(int id,const ExtraRefs& refs) {
    if (!(experiment & X_MRL_MODEL)) return truncCode(CX_N_MRL,extraDirsLegacy,id);
    const auto near=extraMrlPeer(refs);
    if (near.id>=0 && io.bit(CX_N_MRL_PEER+near.state,id==near.id)) return near.id;
    constexpr int sl=int(sizeof(extraSlopes)/sizeof(*extraSlopes));
    auto v=extraDirOf(id);
    const auto base=near.id>=0 ? extraDirOf(near.id) : ExtraDir{};
    const int previous=near.id>=0 ? near.id%sl : sl/2;
    const bool nearOnly=(experiment & X_NEARDIR) && io.bit(CX_R10_NEAR+int(near.id>=0)
                                             +2*int(near.id>=extraDirsLegacy),id>=extraDirsLegacy);
    if (nearOnly) { v.distance=1; v.mix=0; }
    else if (!(experiment & X_FARONLY)) {
      const bool ibp=(experiment & X_IBPONLY) || io.bit(CX_N_MRL_TUPLE+int(base.mix==2),v.mix==2);
      if (ibp) { v.distance=1; v.mix=2; }
      else { v.distance=2+io.bit(CX_N_MRL_TUPLE+2+int(base.distance==3),v.distance==3);
             v.mix=io.bit(CX_N_MRL_TUPLE+4+int(base.mix==1),v.mix==1); }
    } else {
      v.distance=2+io.bit(CX_N_MRL_TUPLE+2+int(base.distance==3),v.distance==3);
      v.mix=io.bit(CX_N_MRL_TUPLE+4+int(base.mix==1),v.mix==1);
    }
    const auto& e=refs.a[v.distance-1];
    int possible=0;
    for (int a=0;a<2;++a) if (extraDirAllowed(refs,{a,0,v.distance,v.mix})) possible|=1<<a;
    ck(possible!=0);
    v.axis=possible==3 ? base.axis^io.bit(CX_N_MRL_TUPLE+6+int(near.id>=0),v.axis!=base.axis) : int(possible==2);
    const int pivot=near.id>=0 && v.axis==base.axis ? previous : sl/2;
    const int delta=stepBoundedSigned(io,id%sl-pivot,-pivot,sl-1-pivot,CX_N_MRL_SLOPE+24*int(near.id>=0 && v.axis==base.axis));
    (void)e;
    const int kind=nearOnly ? 5 : v.mix==2 ? 0 : 1+2*(v.distance-2)+v.mix;
    return (2*kind+v.axis)*sl + pivot + delta;
  }
