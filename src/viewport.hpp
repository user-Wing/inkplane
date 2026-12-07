#pragma once
#include <cmath>

// Lanczos-3 over pixel centres. Each axis rounds to 8 bits.
static uint32_t axisWeights(std::vector<uint32_t>& table, uint32_t src, uint32_t dst) {
  if (src == dst) {
    for (uint32_t i=0; i<dst; ++i) table.insert(table.end(), {i,1,1u<<22});
    return 3;
  }
  const double scale = double(src)/dst, filter = std::max(1.0,scale), radius = 3*filter;
  const uint32_t stride = 3 + 2*uint32_t(std::ceil(radius));
  const size_t begin = table.size();
  table.resize(begin + size_t(dst)*stride);
  std::vector<double> weights(stride);
  auto sinc=[](double x) {
    if (x==0) return 1.0;
    const double t=x*3.14159265358979323846;
    return std::sin(t)/t;
  };
  for (uint32_t i=0; i<dst; ++i) {
    const double center=(i+.5)*scale;
    const int first=std::max(0,int(center-radius+.5)), end=std::min(int(src),int(center+radius+.5));
    auto* row=table.data()+begin+size_t(i)*stride;
    row[0]=first; row[1]=end-first;
    double sum=0;
    for (int j=first; j<end; ++j) {
      const double x=(j-center+.5)*(1.0/filter);
      weights[j-first] = x>=-3 && x<3 ? sinc(x)*sinc(x/3) : 0;
      sum += weights[j-first];
    }
    for (int j=0; j<end-first; ++j) row[j+2]=uint32_t(int(std::round(weights[j]/sum*(1<<22))));
  }
  return stride;
}
