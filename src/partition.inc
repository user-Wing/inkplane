bool route15=false, advanced15=false, hier15=false;
std::ofstream train15;
size_t routeStops15=0, treeStops15=0, routedRect15=0;
using Features15=std::array<int,8>;

Features15 features15(int x,int y,int n,double cost) const {
  const auto st=activity.block(x,y,n,n);
  const int p0=src[y*W+x], p1=src[y*W+x+n-1], p2=src[(y+n-1)*W+x], p3=src[(y+n-1)*W+x+n-1];
  int dx=abs(p1-p0)+abs(p3-p2), dy=abs(p2-p0)+abs(p3-p1);
  return {n,int(residualSearch),q,16*(st.high-st.low)/q,16*st.noise/q,16*st.line/q,
          min(65535,int(64*cost/(n*n*double(q)*q))),16*abs(dx-dy)/(q+dx+dy)};
}
static bool tree15(const Features15& f) {
#include "learned_tree.inc"
}
bool routedNode15(int x,int y,int n) const {
  if(!route15 || n>16) return false;
  const auto s=activity.block(x,y,n,n);
  return s.high-s.low<=3*q || (s.line*4<s.noise && s.noise>=q/2);
}
void observe15(const Features15& f,double leaf,double best) {
  if(!train15.is_open()) return;
  for(int v:f) train15<<v<<',';
  train15<<leaf<<','<<best<<'\n';
}
