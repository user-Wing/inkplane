// Private decoder instrumentation. Never consulted by prediction, syntax, or AC state.
enum NtPhase { ntUnknown, ntSplit, ntStepUse, ntStepGeom, ntStepColors, ntRailUse,
               ntRailParams, ntRailRepeat, ntRailShear, ntTemplateUse, ntTxType, ntCflUse, ntStepRepeat, ntCflSlope, ntNewUse, ntNewID, ntMrlMode, ntPalColors, ntPalMap, ntDpcmMode, ntDqUse, ntIbcMode, ntSecondarySelect, ntSecondaryKind, ntSubTx, ntSubTxKind, ntAq, ntEdgePred, ntMacroUse, ntDetailFlag, ntCrossChromaUse, ntCrossChromaSlope, ntJointCfl, ntStepLift, ntField, ntPhases };
enum NtFamily { ntShared, ntBase, ntTemplate, ntRail, ntShear, ntStep, ntBand, ntCfl, ntMrl, ntPalette, ntDpcm, ntIbc, ntMacro, ntDetail, ntCrossChroma, ntJointCflFamily, ntFamilies };
static constexpr const char* ntPhaseNames[] = {"unassigned", "partition", "step_select", "step_geometry",
    "step_colors", "rail_select", "rail_parameters", "rail_repeat", "rail_shear_flag", "template_select", "tx_type", "block_cfl_select", "step_repeat", "block_cfl_slope", "new_intra_select", "new_intra_id", "mrl_parameters", "palette_colors", "palette_map", "dpcm_parameters", "dependent_quant_select", "ibc_vector", "secondary_select", "secondary_transpose", "tx_subpartition", "tx_subpartition_shape", "region_delta_q", "boundary_predictor", "wide_residual_use", "detail_layer_use", "cross_chroma_select", "cross_chroma_slope", "joint_cfl_select", "step_lift_flag", "color_field"};
static constexpr const char* ntFamilyNames[] = {"shared", "base", "template", "rail", "rail_shear", "step", "band", "block_cfl", "mrl", "palette", "dpcm", "ibc", "wide_residual", "wide_detail", "cross_chroma", "joint_cfl"};
static constexpr int ntPhaseBucket[] = {-1, B_SPLIT, B_GEOM, B_GEOM, B_GEOM, B_MODE,
    B_MODE, B_MODE, B_MODE, B_MODE, B_TX, B_MODE, B_GEOM, B_MODE, B_MODE, B_MODE, B_MODE, B_MODE, B_MODE, B_MODE, B_MODE, B_MODE, B_TX, B_TX, B_TX, B_TX, B_MODE, B_MODE, B_MODE, B_MODE, B_MODE, B_MODE, B_MODE, B_GEOM, B_GEOM};
static constexpr const char* ntBucketNames[] = {"other", "geom", "cbp", "sig", "mode", "tx", "split",
    "eob", "level", "low", "sign"};
static_assert(sizeof(ntBucketNames) / sizeof(*ntBucketNames) == NBUCKET);
static_assert(sizeof(ntPhaseNames) / sizeof(*ntPhaseNames) == ntPhases);
static_assert(sizeof(ntPhaseBucket) / sizeof(*ntPhaseBucket) == ntPhases);
static_assert(sizeof(ntFamilyNames) / sizeof(*ntFamilyNames) == ntFamilies);

struct NtCount {
  array<uint64_t, NBUCKET> bits{}, symbols{};
  uint64_t total() const {
    uint64_t sum = 0;
    for (uint64_t b : bits) sum += b;
    return sum;
  }
  void debit(int bucket, size_t n) { bits[bucket] += n; ++symbols[bucket]; }
  void json(ostream& f) const {
    f << "\"bits\":[";
    for (int b = 0; b < NBUCKET; ++b) f << (b ? "," : "") << bits[b];
    f << "],\"symbols\":[";
    for (int b = 0; b < NBUCKET; ++b) f << (b ? "," : "") << symbols[b];
    f << ']';
  }
};
struct NtTx : NtCount {
  uint64_t leaves = 0, nonempty = 0, validSamples = 0;
};
struct NtTrace {
  NtPhase phase = ntUnknown;
  NtFamily family = ntShared;
  NtTx* active = nullptr;
  struct Tile {
    array<unsigned,ntFamilies> area{};
    NtCount res{};
    unsigned line=0,lineResid=0,direction=0;
  } block;
  NtCount syntax[ntPhases][ntFamilies]{};
  NtTx coeff[ntFamilies][4][4][3]{};
  // Indexed by rect/side class. Decoder only: no trial state or encoder bias.
  array<uint64_t,4> stepEligible{}, stepWithPeer{}, stepSelected{}, stepMatched{}, stepEqual{}, stepLiftUsed{};

  void debit(int bucket, size_t n) {
    if (active) {
      ck(bucket == B_CBP || bucket == B_EOB || bucket == B_SIG || bucket == B_LEVEL ||
         bucket == B_LOW || bucket == B_SIGN);
      active->debit(bucket, n);
      block.res.debit(bucket,n);
      if(family>=ntRail && family<=ntBand) block.lineResid+=unsigned(n);
    } else {
      ck(phase != ntUnknown && ntPhaseBucket[phase] == bucket);
      ck(phase==ntDqUse || (((phase == ntTxType || phase == ntSecondarySelect || phase == ntSecondaryKind || phase == ntSubTx || phase == ntSubTxKind || phase == ntEdgePred)) == (family != ntShared)));
      syntax[phase][family].debit(bucket, n);
      if((phase>=ntStepUse && phase<=ntRailShear) || phase==ntStepRepeat || phase==ntStepLift) block.line+=unsigned(n);
    }
  }

  void finish(const char* path, const V& payload, size_t pos) const {
    ck(!active && phase == ntUnknown && family == ntShared);
    uint64_t renorm = 0;
    for (const auto& row : syntax) for (const auto& b : row) renorm += b.total();
    for (const auto& fm : coeff) for (const auto& wr : fm) for (const auto& hr : wr)
      for (const auto& b : hr) {
        ck(b.leaves == b.symbols[B_CBP] && b.nonempty <= b.leaves);
        renorm += b.total();
      }
    const size_t align = (8 - ((renorm + 2) % 8)) % 8;
    ck(pos == renorm + 32 && 8 * payload.size() == pos + 2 + align);
    ck(payload.size() >= 5 && all_of(payload.end() - 4, payload.end(), [](uint8_t v) { return !v; }));
    ck(!(payload[payload.size() - 5] & ((1u << align) - 1)));

    ofstream f(path, ios::binary);
    ck(f.good());
    f << "{\"schema\":1,\"payload_bytes\":" << payload.size() << ",\"decoder_pos\":" << pos
      << ",\"priming_bits\":32,\"unread_bits\":" << 2 + align << ",\"writer_alignment_bits\":" << align
      << ",\"renorm_bits\":" << renorm << ",\"buckets\":[";
    for (int b = 0; b < NBUCKET; ++b) f << (b ? ",\"" : "\"") << ntBucketNames[b] << '"';
    f << "],\"headers\":[";
    bool comma = false;
    for (int k = 1; k < ntPhases; ++k) for (int m = 0; m < ntFamilies; ++m) {
      const auto& b = syntax[k][m];
      if (!b.symbols[ntPhaseBucket[k]]) continue;
      f << (comma ? ",{\"phase\":\"" : "{\"phase\":\"") << ntPhaseNames[k]
        << "\",\"family\":\"" << ntFamilyNames[m] << "\",";
      b.json(f); f << '}'; comma = true;
    }
    f << "],\"line_sharing\":[";
    for (int k=0;k<4;++k) {
      f << (k ? ",{" : "{") << "\"class\":" << k << ",\"eligible\":" << stepEligible[k]
        << ",\"peer_available\":" << stepWithPeer[k] << ",\"selected\":" << stepSelected[k]
        << ",\"kind_axis_match\":" << stepMatched[k] << ",\"exact_tuple\":" << stepEqual[k]
        << ",\"lift_used\":" << stepLiftUsed[k] << '}';
    }
    f << "],\"coefficients\":[";
    comma = false;
    for (int m = 1; m < ntFamilies; ++m) for (int w = 0; w < 4; ++w) for (int h = 0; h < 4; ++h)
      for (int t = 0; t < 3; ++t) {
        const auto& b = coeff[m][w][h][t];
        if (!b.leaves) continue;
        f << (comma ? ",{\"family\":\"" : "{\"family\":\"") << ntFamilyNames[m]
          << "\",\"width\":" << (4 << w) << ",\"height\":" << (4 << h) << ",\"tx\":" << t
          << ",\"leaves\":" << b.leaves << ",\"nonempty_leaves\":" << b.nonempty
          << ",\"valid_samples\":" << b.validSamples << ',';
        b.json(f); f << '}'; comma = true;
      }
    f << "]}\n";
    f.close(); ck(f.good());
  }
};

struct NtPhaseScope {
  NtTrace* t;
  NtPhase saved;
  NtPhaseScope(NtTrace* trace, NtPhase next) : t(trace), saved(t ? t->phase : ntUnknown) {
    if (t) t->phase = next;
  }
  ~NtPhaseScope() { if (t) t->phase = saved; }
};
struct NtFamilyScope {
  NtTrace* t;
  NtFamily saved;
  NtFamilyScope(NtTrace* trace, NtFamily next) : t(trace), saved(t ? t->family : ntShared) {
    if (t) t->family = next;
  }
  ~NtFamilyScope() { if (t) t->family = saved; }
};
template<class F> static auto ntTagged(NtTrace* trace, NtPhase phase, F call) {
  NtPhaseScope scope(trace, phase);
  return call();
}
struct NtCoeffScope {
  NtTrace* t;
  static int sizeIndex(int n) {
    ck(n == 4 || n == 8 || n == 16 || n == 32);
    return n == 4 ? 0 : n == 8 ? 1 : n == 16 ? 2 : 3;
  }
  NtCoeffScope(NtTrace* trace, int bw, int bh, int type, int validSamples) : t(trace) {
    if (!t) return;
    ck(!t->active && t->phase == ntUnknown && t->family != ntShared && type >= 0 && type < 3);
    t->active = &t->coeff[t->family][sizeIndex(bw)][sizeIndex(bh)][type];
    t->block.area[t->family]+=validSamples;
    ++t->active->leaves;
    t->active->validSamples += validSamples;
  }
  void nonempty(int any) { if (t) t->active->nonempty += any != 0; }
  ~NtCoeffScope() { if (t) t->active = nullptr; }
};
void static ntValidateInput(int version, int depth, int flags, int qm, int tools, bool tagged) {
  ck((version == 3 || version == 5 || version == 15) && depth == 10 && flags == 31493 && qm == 2 && tools == 111 && !tagged);
}
