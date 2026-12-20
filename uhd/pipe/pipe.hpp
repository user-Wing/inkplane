#pragma once
#include "wide_bank.hpp"
#include <memory>
#include <vector>
#include <string>
namespace pipe2 {
struct Time {
 double init=0,stage=0,h2d=0,kernel=0,reduce=0,d2h=0,sync=0,wall=0;
};
double threadMs();
struct Device;
struct SignBatch {
 std::vector<int> offsets,input;
 std::vector<unsigned> votes;
};
struct Frame {
 Device* gpu=nullptr;
 const Pixel* src=nullptr;
 int mode=0,flags=0,wide=0;
 size_t transfer=0;
 Matrices matrices{};
 std::unique_ptr<WideBank> cpuWide;
 const WideBank* bank=nullptr;
 double dct=0,signKernel=0,signWall=0;
 size_t signTransfer=0;
 Time pre,post;
 using Matrix=Wide[Classes][K][K+1];
 Matrix sums{};
 std::vector<Pick> host;
 const Pick* picks=nullptr;
 unsigned long long fingerprint=0;
 std::string error;
 void begin(const unsigned char* raw,int q);
 void end();
 void vote(SignBatch& batch);
 bool fit(const unsigned char* rec,int weight);
};
}
