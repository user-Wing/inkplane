  // Truncated 64-point primary DCT in each direction, with the low 32x32
  // lattice in the existing coefficient coder. Not the AV2 integer transform.
  void long64Tx(int bw,int bh,int x,int y,const int* pre,int* co,const int* qs,int* res,bool forward,I* target,int kernel,const int* projected=nullptr) const {
    constexpr int n=64,S=4096;
    const auto* hx=(kernel&1)?wideDstBasis:long64Basis;
    const auto* vy=(kernel&2)?wideDstBasis:long64Basis;
    int temp[64*32];
    if (forward) {
      for (int v=0;v<n;++v) {
        int row[64];
        for (int i=0;i<n;++i) row[i]=(projected?projected[n*v+i]:src[size_t(y+v)*W+x+i])-pre[n*v+i];
        if (d==10) {
          static const SpeedDot dot=chooseSpeedDot();
          static const auto bases=[] {
            array<array<array<int16_t,64>,32>,2> t{};
            for (int d=0;d<2;++d) for (int u=0;u<32;++u) for (int j=0;j<64;++j)
              t[d][u][j]=int16_t(d?wideDstBasis[u][j]:long64Basis[u][j]);
            return t;
          }();
          int16_t narrow[64];
          for (int i=0;i<n;++i) narrow[i]=int16_t(row[i]);
          for (int u=0;u<bw;++u) temp[u*n+v]=dot(narrow,bases[kernel&1][u].data());
        } else {
          for (int u=0;u<bw;++u) {
            int t=0;
            for (int i=0;i<n;++i) t+=row[i]*hx[u][i];
            temp[u*n+v]=t;
          }
        }
      }
      for (int v=0;v<bh;++v) for (int u=0;u<bw;++u) {
        I s=0;
        for (int i=0;i<n;++i) s+=I(temp[u*n+i])*vy[v][i];
        const int p=v*bw+u;
         co[p]=rnd(s,I(S)*S*qs[p]);
         if (target) target[p]=rnd(s*IPC1_NORM,I(S)*S);
      }
    } else {
      int live[32],nl=0;
      for (int u=0;u<bw;++u) {
        int pair[32],z=0;
        for (int v=0;v<bh;++v) if (co[v*bw+u]) pair[z++]=v;
        if (!z) continue;
        for (int j=0;j<n;++j) {
          I s=0;
          for (int i=0;i<z;++i) {const int v=pair[i];s+=I(co[v*bw+u])*vy[v][j];}
          temp[j*bw+u]=rnd(s,S);
        }
        live[nl++]=u;
      }
      for (int j=0;j<n;++j) for (int i=0;i<n;++i) {
        I s=0;
        for (int z=0;z<nl;++z) {const int u=live[z]; s+=I(temp[j*bw+u])*hx[u][i];}
        res[j*n+i]=rnd(s,S);
      }
    }
  }
