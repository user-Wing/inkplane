#include "routes.inc"
  bool nativeFast=false,checkWide=false;
  int experiment = 0;
  bool lumaExperiment=false, boundaryMap=false;
  bool relaxPartition = false, refineLine = false;
  const vector<uint16_t>* lumaQ3 = nullptr;
  void setExperiment(int mask) {
    experiment = io.xSyntax = mask;
    if (mask) io.p.resize((mask & X_RECT_WIDE) ? NCTX_R18 : (mask & X_MACRO) ? NCTX_R14 : (mask & X_EDGEPRED) ? NCTX_R11 : (mask & (X_AQ|X_NEARDIR)) ? NCTX_R10 : (mask & X_TXSUB) ? NCTX_R9 : (mask & (X_STX|X_TAIL)) ? NCTX_R : (mask & (X_IBC_LS|X_IBC_1PX)) ? NCTX_X : (mask & (X_MRL_MODEL | X_IBC)) ? NCTX_X_V6 : (mask & X_COEFF5) ? NCTX_X_V5 : (mask & X_DQ) ? CX_N_B5 : (mask & X_NEW) ? NCTX_X_INTRA : NCTX_X_LEGACY,2048);
  }
  ActivityView activity;
  const Activity* fineFrame = nullptr;
  int finePlane = 0;
  mutable size_t fineLookups = 0, fineCandidates = 0;
  mutable size_t stepPruned = 0, stepFits = 0, flatLeaves = 0, noiseTrials = 0;
  bool profile = false;
  bool fastPartition = false;
  int speedBudget=0;
  bool fastPath=false;
  bool scalarGuide=false, pruneMacro=false;
  int preset = 0, lineBonus = 0, deadZone = 75;
  mutable size_t fitSamples = 0;
  mutable double fitSampleMs = 0;
  std::array<std::vector<int>,32> quantMatrices;

  const int* cachedSteps(int bw, int bh, int type) {
    auto& steps = quantMatrices[2*(4*sizeCls(bw)+sizeCls(bh)) + int(qmProfile && type != 0)];
    if (steps.empty()) {
      steps.resize(bw*bh);
      leafSteps(bw,bh,type,steps.data());
    }
    return steps.data();
  }

  bool omitRail(int x, int y, int bw, int bh) const {
    if (!activity.cells) return false;
    const auto s = activity.block(x,y,bw,bh);
    return s.high - s.low < q || (s.noise >= std::max(4,q/4) && 4*s.line < s.noise);
  }

  bool omitStep(int x, int y, int bw, int bh) const {
    if (!activity.cells) return false;
    const auto s = activity.block(x,y,bw,bh);
    const bool weak = s.high - s.low < std::max(6,(stepQuant()+3)/4);
    // Flat cells cannot have a STEP seed. In noisy cells spending a full
    // shape fit is a speed-7 search decision and can change the chosen leaf.
    if (weak || (s.noise >= std::max(4,q/3) && 4*s.line < s.noise &&
                 !(fineFrame && fineFrame->lineAt(finePlane,gpuX+x,gpuY+y,bw,bh).levels))) {
      ++stepPruned;
      return true;
    }
    return false;
  }

  bool flatLeaf(int x, int y, int n) {
    if (!activity.cells) return false;
    const auto s = activity.block(x,y,n,n);
    if (s.high - s.low > std::max(2,q/3)) return false;
    ++flatLeaves;
    return true;
  }

  // Compare square leaves against their quad children with the real coder.
  // Once an 8x8 reaches the noise floor or has a fitted edge, retain the leaf.
  bool endFastTree(int x, int y, int n) const {
    if (relaxPartition || !fastPartition || n != 8) return false;
    const auto s = activity.block(x,y,n,n);
    return !residualSearch || s.high-s.low <= 2*q ||
        (fineFrame && s.noise <= q/4 && stepExtent(x,y,n,n) && fineFrame->lineAt(finePlane,gpuX+x,gpuY+y,n,n).levels);
  }

  bool forceFastQuad(int x, int y, int n) const {
    if (!fastPartition || n < 16 || (preset==2 && speedBudget<4)) return false;
    const auto s = activity.block(x,y,n,n);
    if (speedBudget>=4) {
      if (n==32) return s.high-s.low > (speedBudget==5 ? 4 : 6)*q;
      return speedBudget==5 && s.high-s.low>4*q && s.noise>q/3 &&
             (!fineFrame || !stepExtent(x,y,n,n) || !fineFrame->lineAt(finePlane,gpuX+x,gpuY+y,n,n).levels);
    }
    return s.high-s.low > 4*q && (n==32 || !fineFrame || !stepExtent(x,y,n,n) ||
        !fineFrame->lineAt(finePlane,gpuX+x,gpuY+y,n,n).levels);
  }

  bool tryLineSplit(int x, int y, int n, int split) const {
    if (preset!=1 && preset!=2) return true;
    if (n!=8 && n!=16) return false;
    if (!fineFrame) return true; // CPU evaluates line proposals during the split trial.
    const int bw=split==SPLIT_V ? n/2 : n, bh=split==SPLIT_H ? n/2 : n;
    const auto fitted = [&](int tx,int ty) {
      return stepExtent(tx,ty,bw,bh) && fineFrame->lineAt(finePlane,gpuX+tx,gpuY+ty,bw,bh).levels;
    };
    return fitted(x,y) || fitted(x+n-bw,y+n-bh);
  }

  // Expand the native 10-bit plane directly into the encoder's padded rows.
  // srcStride is measured in samples, so tiles use the full frame's stride.
  void inputPlane10(const uint8_t* input, int srcStride) {
    src.resize(size_t(W)*H);
    const auto limit = _mm_set1_epi16(1023);
    for (int j = 0; j < h; ++j) {
      const uint8_t* row = input + size_t(j)*srcStride*2;
      int* dst = src.data() + size_t(j)*W;
      int i = 0;
      for (; i+8 <= w; i+=8) {
        auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row+2*i));
        ck(_mm_testz_si128(_mm_subs_epu16(v,limit), _mm_set1_epi32(-1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+i), _mm256_cvtepu16_epi32(v));
      }
      for (; i<w; ++i) {
        dst[i] = row[2*i] | int(row[2*i+1]) << 8;
        ck(dst[i] <= 1023);
      }
      std::fill(dst+w, dst+W, dst[w-1]);
    }
    for (int j = h; j < H; ++j)
      std::copy_n(src.data() + size_t(h-1)*W, W, src.data() + size_t(j)*W);
  }

  void outputPlane10(uint8_t* output, int dstStride,int begin=0,int end=INT_MAX) const {
    for (int j=begin;j<min(h,end);++j) {
      auto* row = output + size_t(j)*dstStride*2;
      const int* values = rec.data() + size_t(j)*W;
      int i = 0;
      for (; i+8 <= w; i+=8) {
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values+i));
        auto packed = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v,1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(row+2*i), packed);
      }
      for (; i<w; ++i) {
        row[2*i] = uint8_t(values[i]);
        row[2*i+1] = uint8_t(values[i]>>8);
      }
    }
  }
