# -*- coding: utf-8 -*-
"""Generate av1gpu-kernels.json: one object per GPU kernel, with D3D12 port classification.
All metadata is derived from source inspection of commit 00985f45."""
import os, re, json

ROOT = r"_vendor\av1gpu"
OUT  = r"IPL17-d3d12\notes\av1gpu-kernels.json"
COMMIT = "00985f45dc511beffd02c2414188342923235de7"

def strip_comments(s):
    s = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)

# ---------------------------------------------------------------- smem estimators
EDGE = 160  # AV1G_EDGE_LEN = 16 + 2*64 + 16  (dsp.h:523)

def asmem_bytes(W, H, bps=1):
    """ASmem<W,H,Px> in k_analysis.cuh:20-43 (8-bit)"""
    cm = (H == 64 and W >= 32)
    RS = H + 2
    res = (W * RS if cm else W * H) * 2
    th = max(1, H // 4); TS = W + 1
    tmp = 0 if cm else th * TS * 4
    qInUpper = cm and W == 64
    qInRes = (not cm) and (W >= 32 or H >= 32)
    qs = 0 if (qInRes or qInUpper) else W * H * 2
    return res + tmp + qs + 4 * EDGE * bps + 2 * 4 + 32 * 4 + 32 * 4

CDFS = 12512  # sizeof(av1g_cdfs) = 6256 uint16, from cdfctx.h:12-88 mental sum

# ---------------------------------------------------------------- metadata table
# key: (relpath, kernel name)
# values: dict with what / dbranch / smem / warp / atomics / sort / dynpar / tex / fp16 / int8 / port / why
#
# dbranch  = "yes" if there is data-dependent branching that causes warp divergence in hot paths
# smem     = int bytes (0 if none) or a string note
# warp     = description of warp intrinsic use, or "none"
# port     = direct-hlsl | needs-wave-rewrite | needs-serial-rethink

M = {}

def add(path, name, **kw):
    M[(path, name)] = kw

# =============================================================== av1core/gpu_entropy.cu
P = "av1core/src/gpu_entropy.cu"
add(P,"k_maps", what="1 thread/block: writes the 4x4 mode-info maps (MiSize, YMode, Skip, TxSize) for every 4x4 unit of a block; also palette maps for screen-content frames",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Pure scalar 4x4 map fill; the only non-portable part is __ldg on input arrays, which becomes an SRV.")
add(P,"k_palblocks", what="Maps batch-global block index -> palette index (NO_PAL when none) for palette frames",
    dbranch="yes", smem=0, warp="none", atomics="yes(atomicOr on DevStatus->error?)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="1 thread / palette entry, scalar; atomics are InterlockedAdd/Or which D3D12 has.")
add(P,"k_palsym", what="Palette colour symbolization for one plane (luma or U/V pair), mirroring Encoder::code_palette_colors",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Scalar symbol emission into a pre-sized stream; contains groupshared but no warp intrinsics.")
add(P,"k_iscan", what="Fills the inverse-scan tables used by coefficient symbolization (constant data)",
    dbranch="no", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Constant table generation, trivially portable (or replaced by a static buffer).")
add(P,"k_txctx", what="1 thread/tx block: computes eob, culLevel, dcCategory and scatter them into the per-plane 4x4 coefficient-context maps",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Straight scalar context derivation; 41 LOC, no warp-level constructs.")
add(P,"k_check_trusted", what="Debug gate: compares the closed loop's trusted records (eob/type/levels) against the symbolizer's derived ones",
    dbranch="yes", smem=0, warp="none", atomics="yes(atomicAdd on DevStatus counters)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Keep this during the port: it is the cheapest way to catch symbolization divergence. Scalar + atomicAdd.")
add(P,"k_txsym", what="Coefficient syntax of one tx block (183 LOC): all_zero, tx type, eob, coeff_base(_eob), coeff_br, signs, Golomb; EMIT=false runs a counting-only pass",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="The single most portable important kernel: pure scalar AV1 coefficient syntax, zero warp intrinsics. Port this first (stage P0).")
add(P,"k_sbsym", what="1 thread/64x64 SB: partition-tree walk + mode-info syntax emission; consumes the k_sbs/k_tiles tile metadata",
    dbranch="yes", smem=0, warp="none", atomics="yes(stream slot reservation)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Scalar recursive partition walk (37 LOC); __ballot-free. Direct HLSL with InterlockedAdd for slot claims.")
add(P,"k_entropy", what="Baseline range coder: one thread per tile, CDF state in global memory (g_entropy_mode 0)",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="needs-wave-rewrite", why="Fully serial per tile and keeps CDFs in global memory (slow); it exists only as an A/B reference for g_entropy_mode. Port k_entropy_win's successor instead.")
add(P,"k_entropy_smem", what="Range coder with the tile's CDF state in groupshared, AV1G_ENT_TPB=4 tiles per CUDA block (= 4 x 12,512 B = 48.9 KB smem)",
    dbranch="yes", smem=4*CDFS, smem_note="AV1G_ENT_TPB=4 tiles x sizeof(av1g_cdfs) 12512 = 50048 B", warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="needs-serial-rethink", why="48.9 KB groupshared exceeds the D3D12-guaranteed 32 KB, and it is a non-default reference path (g_entropy_mode 1). Do not port; the tile-per-CTA form (k_entropy_win) is the one to carry forward.")
add(P,"k_entropy_warp", what="1 warp per tile, CDF state in groupshared (12,512 B), lane 0 runs od_ec and the other lanes adapt CDF entries in parallel (g_entropy_mode 2)",
    dbranch="yes", smem=CDFS, warp="lane 0 = coder, lanes 1..31 = parallel CDF adaptation (warp-synchronous, no shuffle)", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="needs-wave-rewrite", why="The CDF adaptation is spread over 31 lanes while lane 0 runs the serial coder; HLSL has no per-lane role split without an explicit WaveReadLaneAt/branch structure. A workable but non-trivial rewrite.")
add(P,"k_entropy_win", what="Windowed warp range coder, 158 LOC: 3 warps/tile x 32-symbol windows; warp0 = phase A (lane-parallel CDF adaptation via __match_any_sync grouping, into ring[8][32]), warp1 lane0 = phase B1 (range normalization + carry), warp2 lane0 = phase B2 (low end/bytes); cost = max(A,B1,B2)",
    dbranch="yes", smem=14704, smem_note="sizeof(av1g_cdfs) 12512 + WinShared 2192 (ring[8][32] + ring2[8][32] + sw[32] + 4 ints)", warp="__match_any_sync (CDF grouping), __reduce_max_sync (PROF only), __syncwarp, __threadfence_block", atomics="yes(ring handoff via volatile+vstore, no atomic)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="needs-serial-rethink", why="TOP RISK R3: __nanosleep spin + volatile ring handoff between warps inside one CTA. D3D12 has no __nanosleep and does not guarantee forward progress for a spinning wave, so this can deadlock. Also __match_any_sync -> WaveMatch is constrained to wave32 on AMD [unverified]. Must be rebuilt as one-warp-serial or two-warp double-buffered.")
add(P,"k_put", what="Uploads a Chunk<T,K> of frame/tile descriptors into device memory (host->device staging helper)",
    dbranch="no", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Trivial copy kernel; can be deleted entirely by mapping the descriptor buffer as an upload-heap resource.")
add(P,"k_cdf_defaults", what="Writes one default CDF image per coefficient q-context (4 images)",
    dbranch="no", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="4-thread constant initializer; becomes a small copy/clear.")
add(P,"k_blocks", what="Prep, 1 thread/block: frame, tile, global tx-block index, SB starts, decode-order validation",
    dbranch="yes", smem=0, warp="none", atomics="yes(DevStatus error flags, sbFirst min-reduction)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Scalar bookkeeping pass; InterlockedMin/Or replace the CUDA atomics one-for-one.")
add(P,"k_sbs", what="1 thread/SB: SB block ranges (firstBlock/endBlock) from the decode-order block list",
    dbranch="yes", smem=0, warp="none", atomics="yes(DevStatus)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Scalar range recording, 23 LOC.")
add(P,"k_tiles", what="1 warp/tile: tile block range + the delta-q CurrentQIndex chain before every SB (warp scan over __ballot_sync/__clz/__shfl_sync)",
    dbranch="yes", smem=0, warp="__ballot_sync + __clz + __shfl_sync (prefix scan along the decode order, 30 LOC)", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Textbook warp prefix-scan: WaveActiveBallot + WavePrefixCountBits + WaveReadLaneAt map 1:1. One of the cleanest ports in the repo.")
add(P,"k_tilerange", what="Per tile: symbol range [tb,te), frame q index, payload capacity (symbols/2 + 256 bytes)",
    dbranch="yes", smem=0, warp="none", atomics="yes(DevStatus symbol-overflow flag)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Scalar range computation from a prefix-summed item offset array.")
add(P,"k_pack", what="Copies each tile's payload from the staging arena (capacity-pitched) into one tightly packed buffer, one CTA per tile",
    dbranch="yes", smem="shared (staging copy)", warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Byte-copy with groupshared staging; direct HLSL. This is where you verify the range coder emitted byte-identical output.")

# =============================================================== av1core/gpu_postfilter.cu
P = "av1core/src/gpu_postfilter.cu"
add(P,"k_mark", what="Marks, per block, whether CDEF is active for its superblock (f.cdefIdx seeding)",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="10 LOC scalar scatter.")
add(P,"k_deblock", what="Applies AV1 deblocking for one filter pass; 1 thread per (plane, 4x4 edge position), blockIdx.z = plane",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Edge-parallel bit-exact filter over typed UAV planes; no warp constructs. Note D3D12 UAV typed read/write of the recon planes needs care with pitch.")
add(P,"k_cdef_dir", what="Computes the CDEF block direction (and variance) for every 8x8 of every plane",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Scalar 8x8 direction search, 10 LOC.")
add(P,"k_cdef", what="Applies CDEF: one CTA per 64x64; the deblocked SB + 2-sample halo staged in groupshared, then one thread per sample runs av1g_cdef_filter",
    dbranch="yes", smem=28896, smem_note="4:4:4 worst case 28896 B; 4:2:0 = 15584 B (tl 68x68 int16 + tc[2][TCxTC] int16 + off[2][8][12] + bp[64][6])", warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Classic halo-staged tile filter. 28.9 KB at 4:4:4 is under the 32 KB D3D12 guarantee but with only 3.8 KB headroom; at 64 KB actual hardware TGSM it is comfortable.")

# =============================================================== av1f/lfsearch.cu
P = "av1f/src/lfsearch.cu"
add(P,"k_sse", what="Deblocking candidate SSE: applies a candidate level set to scratch copies and accumulates per-plane SSE vs source",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync butterfly sum (o=16..1)", atomics="yes(atomicAdd on per-candidate accumulators)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Full-warp xor butterfly is WaveActiveSum; atomicAdd on unsigned long long exists in D3D12 as InterlockedAdd on uint64.")
add(P,"k_wmap", what="Builds the per-8x8 weighting map for SSIM-scaled deblocking search (aom_get_perpixel_variance style), plus a global sum",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync butterfly sum", atomics="yes(atomicAdd(sum, (double)v))", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Warp sum is portable; the double atomicAdd is NOT available on FL 12_2 (no 64-bit float InterlockedAdd) -> two-pass reduce or integer-scaled accumulation.")
add(P,"k_wnorm", what="Normalizes the weight map by its global sum",
    dbranch="no", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Elementwise scale, 4 LOC.")
add(P,"k_lf_tiles2", what="Fused deblocking search over luma+chroma in one pass; max edges per pass LF_E0=704 / LF_E1=576; per-pass reduction for all planes",
    dbranch="yes", smem="shared (edge staging)", warp="__shfl_xor_sync butterfly sum", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Large but structurally plain: edge list in groupshared, warp reduction, per-plane atomics. 131 LOC, the biggest lfsearch kernel.")
add(P,"k_lf_tiles_1p", what="Fused deblocking search, one plane per CTA (the 4:4:4 / 10-bit path); LF1_E0=400, LF1_E1=320 edges per pass",
    dbranch="yes", smem="shared (edge staging)", warp="__shfl_xor_sync butterfly sum", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Same structure as k_lf_tiles2 with a single plane; template on BD maps to an hlsl template or two entry points.")
add(P,"k_cdef_idx_norm", what="Normalizes CDEF per-8x8 index/strength records after the RD choice",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="4 LOC scalar fixup.")
add(P,"k_cdef_sse", what="CDEF strength SSE table (8-bit scratch-frame variant): one CTA per 64x64, per-pixel primary contribution per primary strength and secondary per secondary strength, shared across all npri x nsec candidates",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync butterfly sum", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="The algorithmic trick (npri*4 + nsec*16 constrain() calls instead of 12*npri*nsec) ports unchanged; only the warp sum needs WaveActiveSum.")
add(P,"k_cdef_sse_t", what="Tiled CDEF SSE table, instantiated per chroma subsampling (the 4:4:4 path)",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync butterfly sum", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Same as k_cdef_sse with an SS template parameter; two HLSL entry points.")
add(P,"k_cdef_sse_t10", what="10-bit CDEF SSE table (libaom compute_cdef_dist_highbd: SSE >> 2*coeff_shift per SB and plane, U+V), uint16_t planes",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync butterfly sum", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Same structure with a bit-depth template; the 10-bit path costs nothing on RDNA3 (integer only, no fp16).")
add(P,"k_cur", what="Computes the current CDEF cost per SB from the per-8x8 strength index tables (greedy preset search step)",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="12 LOC per-SB table lookup and sum.")
add(P,"k_pairs", what="Sums the joint cost of each candidate strength pair per SB (the 'pairs' table for the dual search)",
    dbranch="yes", smem=0, warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="SEL_CHUNK=256 SBs per thread chunk; plain lookup+add.")
add(P,"k_argmin", what="Argmin over the candidate cost table with libaom's tie rule (first index in (j,k) row-major order = strict '<')",
    dbranch="yes", smem=0, warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Tie-break semantics matter for bit-exactness; a single-thread argmin is trivially portable but must reproduce the strict '<'.")
add(P,"k_shift", what="Drops the oldest preset in the CDEF refinement (array shift by one)",
    dbranch="no", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="4 LOC shift; could even run on the host.")
add(P,"k_assign", what="Assigns per-8x8 CDEF indices for a chosen strength set (small-candidate-set path)",
    dbranch="yes", smem=0, warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Table-driven index assignment, 15 LOC.")
add(P,"k_select_small", what="Selects the best strength set for small candidate counts (pairs <= 256, e.g. libaom LVL4: 16 pairs) in one launch, avoiding ~300 tiny launches; uses __launch_bounds__(1024)",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Portable, but [numthreads(1024)] hurts occupancy on 12 CUs; consider splitting to 512 threads or fewer candidates per group.")
add(P,"k_prune", what="Candidate pruning for the exhaustive CDEF search: per plane greedily picks K strengths covering the most SBs (libaom search_one criterion), then gathers the K table columns; __launch_bounds__(1024)",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="The greedy cover is a scalar loop with a per-iteration argmax; the 1024-thread launch bound is the only concern.")
add(P,"k_gather_cols", what="Gathers the K selected strength columns out of the per-SB cost matrix",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="5 LOC gather.")
add(P,"k_deblock_lv", what="Applies deblocking with levels read from device memory, wrapping av1core's bit-exact av1g_lf_edge",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="9 LOC edge filter with an indirect level load.")
add(P,"k_lf_pick", what="Argmin over the 64 deblocking levels per plane (lowest level on ties); chroma forced to 0 if luma is 0",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Tiny argmin; the luma->chroma coupling is a 3-value serial rule.")
add(P,"k_count_active", what="Counts active (filtered) 8x8 blocks per candidate, for the cdef_bits RD decision",
    dbranch="yes", smem=0, warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="6 LOC count with atomics.")
add(P,"k_rd_pick", what="Chooses cdef_bits by RD over the accumulated distortion tables and active counts",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="13 LOC scalar RD comparison; the rate side comes from a constant table, so bit-exactness is easy to verify.")
add(P,"k_assign_dev", what="Assigns per-8x8 CDEF indices when the strength set and bit count are already on the device",
    dbranch="yes", smem=0, warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="15 LOC table assignment.")
add(P,"k_finalize", what="Packs the deblock levels, CDEF strengths/bits and per-SB index tables into the av1f_lf_result the host reads back",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="23 LOC result packing; the readback becomes a D3D12 readback-heap copy + fence.")

# =============================================================== av1f/varboost.cu
P = "av1f/src/varboost.cu"
add(P,"k_vb_luts", what="Builds the variance-boost quantizer LUTs for a given strength (libaom tune=iq variance boost)",
    dbranch="no", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="6 LOC LUT generator; could be host-side.")
add(P,"k_sb_stats", what="Per-SB variance statistics over 8x8 blocks (av1_get_perpixel_variance semantics), 8-bit and 10-bit, with rounding to the 8-bit scale",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="80 LOC of integer SSE accumulation; groupshared reduction. No warp intrinsics.")
add(P,"k_sb_round", what="Converts the per-SB variance statistics into the per-SB delta-q / strength targets (order-dependent rounding pass)",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="41 LOC scalar; the 'order' parameter encodes a host-chosen direction, so bit-exactness is easy to check.")

# =============================================================== encoder/src analysis
P = "encoder/src/k_analysis.cuh"
add(P,"k_analysis", what="Open-loop luma analysis, 193 LOC, one warp per (image, block position) of one block shape: source-edge prediction, SATD screen of 13 modes then 12 angle-delta candidates around the top-2 directional modes, top-K by J_s = SATD + satdLambda*sqrt(lambda)*bits, then exact-rate RD of the top-K with DCT_DCT and a tx-type search for the winner",
    dbranch="yes", smem=18448, smem_note="worst case = k_analysis<32x64,NW=2> = 2 x 9224 B; range across shapes: 6240 B (8x16) .. 18448 B (32x64); 32x32 with NW=4 = 16032 B; 64x64 with NW=1 = 9352 B", warp="__shfl_xor_sync butterfly warp_sum / warp_max / warp_argmin (full-warp mask only), __syncwarp", atomics="no", sort="no", dynpar="no", tex="no(__ldg only)", fp16="no", int8="no",
    port="direct-hlsl", why="All reductions are full-warp (mask 0xffffffff), so WaveActiveSum/WaveActiveMax map directly; __syncwarp can be dropped. The ASmem union is well under 32 KB per group for every shape. Highest-value direct port after the symbolizer.")
P = "encoder/src/k_analysis_small.cuh"
add(P,"k_analysis_small", what="Thread-per-block variant (not warp-per-block) for the shapes of up to 64 pixels (4x4, 4x8, 8x4, 8x8, 4x16, 16x4), 128 threads/CTA, __launch_bounds__(128)",
    dbranch="yes", smem=1232, smem_note="ASmem<8,8> = 1232 B (worst of the thread-per-block shapes); <4,4> = 988 B", warp="__ldg only (no shuffles in the thread-per-block path)", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Simplest possible port: no warp intrinsics at all, one thread per small block.")
add(P,"k_analysis_small6", what="Same as k_analysis_small but with __launch_bounds__(128, 6) for the 4x4/4x8 shapes (6 CTAs per SM measured as optimal on Blackwell)",
    dbranch="yes", smem=1232, smem_note="ASmem<8,8> = 1232 B (worst of the thread-per-block shapes); <4,4> = 988 B", warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Identical body; the minBlocksPerSM hint has no D3D12 equivalent, so just set [numthreads(128,1,1)] and tune groupshared.")
P = "encoder/src/k_analysis_uv.cuh"
add(P,"k_analysis_uv", what="Open-loop chroma pre-analysis (77 LOC) used only when GpParams::uvInDp=1, adding an open-loop chroma RD term to the analysis J for chroma-aware partitioning",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync butterfly", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Same shape as k_analysis but chroma; full-warp reductions only. Off by default in the presets, so it can be deferred.")

P = "encoder/src/k_an_a.cu"
add(P,"k_live16", what="Marks the live 16x16 cells of a batch after flat-area pruning, then compacts them into a list with one ballot+atomicAdd per warp",
    dbranch="yes", smem=0, warp="__ballot_sync + __popc + __shfl_sync (list compaction)", atomics="yes(atomicAdd on L.count)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="The canonical stream-compaction idiom maps perfectly: WaveActiveBallot + WavePrefixCountBits + InterlockedAdd + WaveReadLaneAt.")
P = "encoder/src/k_an_x.cu"
add(P,"k_an_list", what="Staged-analysis block list builder: for each staged shape, tests whether each block should be analysed (flat pruning, core-cell test, 4:1 gate) and compacts the survivors per shape (blockIdx.y = shape)",
    dbranch="yes", smem=0, warp="__ballot_sync + __popc + __shfl_sync", atomics="yes(atomicAdd on per-shape count)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Same compaction idiom as k_live16, with blockIdx.y standing in for the per-shape loop. Direct port.")

# =============================================================== encoder/src k_dp
P = "encoder/src/k_dp.cuh"
add(P,"k_dp", what="Partition DP: 225 LOC, one thread per 64x64 superblock, bottom-up dynamic program over the per-shape J grids considering all ten AV1 partition types (incl. 4-way and 3-way rectangular splits), writing the leaf list in AV1 decode_partition pre-order; also hosts the dp_net8 safety net that makes uncodable leaves codable",
    dbranch="yes", smem=0, warp="none", atomics="yes(atomicAdd on B.stats[5], stats only - does not affect output)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Purely scalar: one thread per SB with no cross-thread communication except a statistics counter. 225 LOC of straight arithmetic translates essentially mechanically - the biggest single 'free' win in the port.")
P = "encoder/src/k_recon_order.cu"
add(P,"k_recon_order", what="Longest-first CTA ordering inside each reconstruction wavefront step: sorts each step's SB list by descending leaf count (hand-written O(n^2) rank, no CUB) so long superblocks start first; 48 KB dynamic groupshared (RC_ORDER_MAX=6144)",
    dbranch="yes", smem=49152, smem_note="dynamic: 2 x 6144 x uint32 = 49152 B (RC_ORDER_MAX=6144), exceeds the D3D12-guaranteed 32 KB", warp="none", atomics="no", sort="yes(hand-written O(n^2) rank sort in shared memory)", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="The O(n^2) rank sort is portable, but the 48 KB dynamic groupshared exceeds the D3D12-guaranteed 32 KB. Lower RC_ORDER_MAX to 4096 (the existing 'too long -> keep list order' fallback at line 17 then never triggers, since a wavefront step on 12 CUs holds far fewer SBs) and it becomes a direct port.")

# =============================================================== encoder/src k_imageops
P = "encoder/src/k_imageops.cu"
add(P,"k_trim_measure", what="Measures every frame of a batch to decide the --trim crop box: per-frame border statistics in one launch per sample size, then the host picks the crop (or skips the frame as blank)",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="40 LOC border measurement with uint64/uint32 accumulators; the only friction is the host readback of the measured box (D3D12 readback heap + fence).")
add(P,"k_gray", what="Converts YCbCr planes to grayscale using ImageMagick 7's rules",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="16 LOC per-pixel rewrite.")
add(P,"k_tone_range", what="Scans the plane range for the tone operators (auto-level / negate)",
    dbranch="yes", smem=0, warp="none", atomics="yes(atomic min/max on the range)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="12 LOC min/max reduction via atomics -> InterlockedMin/Max on uint.")
add(P,"k_tone", what="Applies the per-pixel tone operator (auto-level / negate) to a plane, optionally to the chroma deltas",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="26 LOC per-pixel LUT apply.")

# =============================================================== encoder/src k_leafprep
P = "encoder/src/k_leafprep.cu"
add(P,"k_lp_index", what="One CTA per superblock: works out the above-right / below-left availability flags of every leaf from the partition and lists the leaves that need a shortlist entry (chroma and/or luma tx)",
    dbranch="yes", smem="LpWork lists", warp="__ballot_sync + __popc + __shfl_sync (list compaction)", atomics="yes(atomicAdd on the two list counts)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Compaction idiom again; LP_IX_NT=64 threads per SB. Direct port.")
add(P,"k_lp_uv", what="One warp per listed leaf: SATD screening of the 13 UV modes plus 6 angle deltas around the best directional mode, on SOURCE edges with the closed loop's exact availability, writing the best uvShortlist candidate codes",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync butterfly (leaf's own warp)", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Same warp-reduction shape as k_analysis; the list-consumption logic needs the count read as a uniform value (a single WaveReadLaneAt or an SRV load), which is a small rewrite.")
add(P,"k_lp_tx", what="One warp per listed leaf: ranks every tx type of the block's set against the analysis winner's residual by transform-domain L1 (LP_TX_L1=1), producing the txShortlist bitmask; __launch_bounds__(LP_NT, 4)",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync butterfly", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="needs-wave-rewrite", why="LP_TX_L1 picks L1 over exact D+lambda*R only because it is 3x faster; the per-leaf write is a mask, so the algorithm ports, but the __launch_bounds__ minBlock hint and the warp-aligned leaf slot addressing (gp_short_slot) need re-deriving for D3D12 group sizing.")

# =============================================================== encoder/src k_lossless
P = "encoder/src/k_lossless.cu"
add(P,"k_ll_cost", what="Lossless cost tables: one thread per (plane, 4x4, candidate entry); estimated bits of the 4x4 WHT residual of one prediction, one entry per candidate (mode, angle delta, filter-intra mode) and per above-right / below-left availability; position-major uint16 in 1/16 bit units",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Pure scalar table fill; 27 LOC.")
add(P,"k_ll_shape", what="Lossless: one warp per (shape, block), lanes spread over the 66 luma candidates; J = sum of the block's 4x4 costs (in-block availability exact, corners by the open-loop Z-order guess) + mode bits, plus the best chroma mode's J, written as GpBlockRes.J so the lossy k_dp is reused unchanged",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync (argmin/argmax over 66 candidates by lane folding), __ballot_sync", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="66 candidates over 32 lanes needs a two-round fold; the shuffle idiom is full-warp. Portable but the lane<->candidate index math must be re-checked carefully for wave32.")
add(P,"k_ll_decide", what="Lossless: one CTA per SB; tx layout of the leaves, exact availability (BlockDecoded via an order map), luma and chroma modes from the cost tables, CfL with a full alpha search for 4x4 chroma blocks, into blocks / tx blocks / mode maps; 267 LOC",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__ballot_sync, __shfl_sync, __shfl_xor_sync", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="needs-wave-rewrite", why="The largest kernel in the repo (267 LOC) and the lossless path deliberately has no wavefront, so it leans on intra-CTA ballot/shuffle cooperation heavily. Port after the lossy path works.")
add(P,"k_ll_coeffs", what="Lossless: one CTA per SB; exact prediction of every tx block (edge filter types from the final mode maps, CfL from source luma), levels = av1g_fwht4x4(source - prediction); blocks without residual get skip=1",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="__shfl_xor_sync", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="Per-tx-block prediction + WHT with warps cooperating on the block's samples; full-warp reductions only. 89 LOC.")

# =============================================================== encoder/src k_misc
P = "encoder/src/k_misc.cu"
add(P,"k_pack", what="Packs per-SB output slots into the DecisionRecord arrays in decode order, one CTA per SB; when itemCount is non-null it also sums the symbol count of every tx block (the count pass k_txsym would otherwise rerun) while copying levels",
    dbranch="yes", smem="groupshared (size not resolved statically)", warp="none", atomics="yes", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="60 LOC of cooperative copy with groupshared staging; the symbol-count accumulation is the piece to preserve exactly, since it feeds the CUB scan replacement.")
add(P,"k_set_cdef", what="Fills each block's CDEF index/strength fields from the per-SB chosen strengths",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="10 LOC scatter.")
add(P,"k_ssim_cells", what="tune=iq SSIM rdmult scaling: per-16x16 cell, the log of the normalised SSIM rdmult scale (libaom av1_set_mb_ssim_rdmult_scaling)",
    dbranch="yes", smem=0, warp="none", atomics="yes(atomicAdd to the global sum)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="42 LOC integer SSE/variance accumulation; 8- and 10-bit instantiations map to an hlsl template. The double accumulate is the only care point.")
add(P,"k_ssim_norm", what="Subtracts the frame mean of the per-16x16 SSIM logs (i.e. divides by the geometric mean) and exponentiates",
    dbranch="no", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="4 LOC elementwise normalize.")
add(P,"k_var16", what="Per-16x16 cell: max over its 8x8 blocks of the per-pixel source variance (aom_variance8x8 / highbd_10_variance8x8 semantics), used by the flat-area pruning and by the staged analysis' liveness test",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="20 LOC integer variance; the 10-bit rounding-to-8-bit-scale rule must be reproduced exactly or flat pruning diverges (decisions, not validity).")
add(P,"k_sc_count", what="Screen-content detection per 16x16 luma block, mirroring libaom 3.13 estimate_screen_content_antialiasing_aware (full scan, no fast checkerboard): colour histogram, dominant-value dilation, variance; 8 warps per CTA with 20 KB of groupshared histograms",
    dbranch="yes", smem=20480, smem_note="hist[8][256] uint32 + last[8][256] uint32 + v[8][256] u8 + dil[8][256] u8 = 20480 B", warp="warp-level histograms; __shfl_xor_sync reduction", atomics="yes(atomicAdd(cnt) per image)", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="The 20 KB of groupshared is under the 32 KB guarantee, and the histogram/dilation is scalar per block; the warp reduction is full-warp. 93 LOC but structurally plain.")
add(P,"k_sc_decide", what="Per-image screen-content verdict from the detection counters, written into the device copy of GpImage::sct and the batch flag",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="9 LOC decision; note it mutates the device-side GpImage, which needs a UAV in D3D12.")
add(P,"k_to10", what="8-bit YCbCr -> 10-bit conversion using the full-range unorm mapping libavif applies (Y10 = round(y*1023/255), C10 = clamp(round((c-128)*1023/255)+512))",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="14 LOC per-row integer conversion; 2D grid over rows.")
add(P,"k_rz_v", what="Vertical pass of the separable Lanczos/Mitchell crop+resize: filters the source window's columns into a float plane; with alpha it also writes the alpha-weighted colour and alpha",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="27 LOC per-output-row gather with a host-provided tap table; the filter taps come from the host unchanged.")
add(P,"k_rz_h", what="Horizontal pass of the resize, also converting to the output bit depth and replicating edges to aw x ah; divides by alpha where alpha >= half a step",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="25 LOC per-output-row gather plus the depth conversion.")

# =============================================================== encoder/src k_pal
P = "encoder/src/k_pal.cu"
add(P,"k_pal_an", what="Palette candidates of the open-loop analysis for screen-content frames: one warp per (image, block position) of a palette shape (8x8..64x64, 4x16, 16x4); evaluates luma palettes of 8..2 colours plus the residual through the analysis' exact-rate evaluation, best becomes candidate 0",
    dbranch="yes", smem=9216, smem_note="PalSmem: int16 res[64*64] = 8192 B + uint32 hist[256] = 1024 B (union with other members)", warp="__shfl_sync, __ballot_sync (pal_dev.cuh:38-41) and the analysis reductions", atomics="yes", sort="yes(palette colours are sorted to derive the distinct set, in pal_dev.cuh)", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="One warp per block with full-warp ballot and a shared-memory sort of the palette colours; the sort is small (<=64 distinct values in the block) so it ports as a groupshared insertion/bitonic sort.")

# =============================================================== encoder/src k_recon
P = "encoder/src/k_recon.cuh"
add(P,"k_recon", what="Closed-loop decision + reconstruction, 116 LOC body (1782-line file with helpers), one CTA of 4 warps per 64x64 superblock, launched once per SB-wavefront step: re-evaluates the analysis top-K with the REAL reconstructed edges and exact contexts, tx-type search (limited by txShortlist), chroma modes + CfL, quantization with QMs and per-SB delta-q, then the exact integer inverse transform of the AV1 spec to produce a bit-exact reconstruction",
    dbranch="yes", smem=23648, smem_note="8-bit 4:2:0 ~22.3 KB, 10-bit ~24.5 KB (RcUnion 17664 B + qfin 2048 B + bdm 216 B + 2x3x160 Px edge rows + 2x4x160 per-warp filtered edges + task tables)", warp="__shfl_xor_sync (full warp and HALF-warp subsets: rc_eval.cuh RcLanes<16> with mask 0xffff), __syncwarp, __shfl_sync",
    atomics="yes(atomicMax on finEob, record slot reservation)", sort="no", dynpar="no", tex="no(__ldg only)", fp16="no", int8="no",
    port="needs-serial-rethink", why="TOP RISK R1: RcGrp uses named barriers bar.sync 2,64 and bar.sync 3,64 (k_recon.cuh:128-129,763-765) to run the U and V chroma finals concurrently on two 64-thread halves of the CTA, and rc_eval.cuh:26-29 builds half-warp reduction masks. D3D12 has only a whole-group barrier and whole-wave reductions, so this must be restructured (serialize U and V, or split into two groups) - the only place in the repo that needs an algorithmic change.")

# =============================================================== ingest
P = "ingest/src/kernels.cu"
add(P,"idct_kernel", what="One thread per 8x8 JPEG block: dequantize and run libjpeg-turbo jpeg_idct_islow (CONST_BITS=13, PASS1_BITS=2, same range-limit table semantics) into the native component plane; for luma also builds the activity map",
    dbranch="yes(per-coefficient zeroness, but uniform across the block)", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="101 LOC of integer butterfly arithmetic, one thread per block: the most mechanical port in the repo. The only prerequisite is that CPU-side libjpeg entropy decoding still stages the quantized coefficients into a pinned/upload buffer.")
add(P,"finalize_kernel", what="Native component planes -> output planes: replicate visible edges, resample native sampling to 4:2:0 (2x2 box, libjpeg h2v2_downsample rounding bias 1,2,1,2) or to 4:4:4 (libjpeg-turbo jdsample.c upsampling), optional EXIF orientation; 4 output pixels per thread, 64x16 tiles",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="37 LOC tile-based resampling; bit-exactness against libjpeg-turbo requires reproducing the rounding bias, which is a constant.")
add(P,"act_remap_kernel", what="Remaps the JPEG activity map into the oriented block grid (only when rotating on the GPU)",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="24 LOC index remap.")
add(P,"act_pixel_kernel", what="Builds the per-block activity/pixel descriptor from the quantized coefficients (nnz-style activity used downstream)",
    dbranch="yes", smem=0, warp="none", atomics="no", sort="no", dynpar="no", tex="no", fp16="no", int8="no",
    port="direct-hlsl", why="51 LOC integer scan over the coefficient block.")

# ---------------------------------------------------------------- scan + emit
def strip1(s):
    s = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def remove_launch_bounds(s):
    """Remove __launch_bounds__(...) including nested parentheses."""
    out = []
    i = 0
    key = "__launch_bounds__"
    while True:
        j = s.find(key, i)
        if j < 0:
            out.append(s[i:])
            break
        out.append(s[i:j])
        k = s.find("(", j + len(key))
        if k < 0:
            out.append(s[j + len(key):])
            break
        depth = 0
        m = k
        while m < len(s):
            if s[m] == "(":
                depth += 1
            elif s[m] == ")":
                depth -= 1
                if depth == 0:
                    break
            m += 1
        i = m + 1
    return "".join(out)

kernels = []
missing = []
skip_dirs = (".git", "bench", "tests")
for dp, dn, fn in os.walk(ROOT):
    parts = set(dp.split(os.sep))
    if parts & set(skip_dirs):
        continue
    for f in sorted(fn):
        if not f.endswith((".cu", ".cuh")):
            continue
        full = os.path.join(dp, f)
        rel = os.path.relpath(full, ROOT).replace("\\", "/")
        raw = open(full, encoding="utf-8", errors="replace").read()
        cl = strip1(raw).split("\n")
        for i, l in enumerate(cl):
            if "__global__" not in l:
                continue
            blob = ""; j = i
            while j < len(cl) and j < i + 20:
                blob += " " + cl[j]
                t = remove_launch_bounds(blob)
                if re.search(r"void\s+(\w+)\s*\(", t):
                    break
                j += 1
            t = remove_launch_bounds(blob)
            mm = re.search(r"void\s+(\w+)\s*\(", t)
            name = mm.group(1) if mm else "?"
            k = i
            while k < len(cl) and "{" not in cl[k]:
                k += 1
            depth = 0; end = None
            for x in range(k, len(cl)):
                depth += cl[x].count("{") - cl[x].count("}")
                if depth <= 0:
                    end = x + 1
                    break
            if end is None:
                end = len(cl)
            lb = re.search(r"__launch_bounds__\s*\(([^)]*)\)", " ".join(cl[i:i+4]))
            meta = M.get((rel, name))
            if meta is None:
                missing.append((rel, name, i + 1))
                meta = dict(what="(metadata not recorded)", dbranch="unknown", smem=0, warp="none",
                            atomics="unknown", sort="unknown", dynpar="no", tex="no", fp16="no",
                            int8="no", port="direct-hlsl", why="(not classified)")
            smem = meta["smem"]
            smem_note = meta.get("smem_note")
            kernels.append({
                "name": name,
                "source_file": rel,
                "line": i + 1,
                "approx_loc": end - i,
                "launch_bounds": lb.group(1).strip() if lb else None,
                "computes": meta["what"],
                "data_dependent_branching": meta["dbranch"],
                "shared_memory_bytes": smem if isinstance(smem, int) else 0,
                "shared_memory_note": smem_note if smem_note else (None if isinstance(smem, int) else smem),
                "warp_intrinsics_shuffle": meta["warp"],
                "atomics": meta["atomics"],
                "sort": meta["sort"],
                "dynamic_parallelism": meta["dynpar"],
                "textures": meta["tex"],
                "fp16_or_int8_compute": meta["fp16"] if meta["fp16"] != "no" else meta["int8"],
                "d3d12_port": meta["port"],
                "d3d12_justification": meta["why"],
            })

kernels.sort(key=lambda z: (z["source_file"], z["line"]))

by_port = {}
for kk in kernels:
    by_port.setdefault(kk["d3d12_port"], []).append(kk["name"])

doc = {
    "project": "maddog107/av1gpu",
    "repo_url": "https://github.com/maddog107/av1gpu",
    "license": "BSD-2-Clause",
    "commit": COMMIT,
    "commit_describe": "v0.13.0-9-g00985f4",
    "local_clone": r"_vendor\av1gpu",
    "analyzed_on": "2026-12-06",
    "analysis_method": "static source inspection (the project cannot be built or run on the target machine: no CUDA toolkit, no NVIDIA GPU)",
    "target_machine": {
        "os": "Windows 11",
        "cpu": "AMD Ryzen 7 7840HS (8C/16T)",
        "ram_gb": 31,
        "gpu": "AMD Radeon 780M (RDNA3, 12 CU, WDDM 3.1, D3D12 feature level 12_2, no CUDA, no tensor cores)",
        "vram_dedicated_mb": 512,
        "vram_shared_mb": 16021,
        "cuda": False,
        "shader_model": "6.7 (feature level 12_2) -> Wave intrinsics and WaveMatch available",
        "toolchain_present": ["MSVC 14.44 BuildTools", "Windows SDK 10.0.26100", "fxc.exe", "dxc.exe"],
    },
    "schema_note": "one object per __global__ kernel. shared_memory_bytes is 0 when the kernel uses none; a string in shared_memory_note means the size is dynamic or estimated and is explained there.",
    "port_legend": {
        "direct-hlsl": "semantics map one-to-one; mostly syntax plus WaveActive*/WaveReadLaneAt substitutes",
        "needs-wave-rewrite": "relies on sub-warp masks, warp-to-warp handoff, or warp role splitting that HLSL cannot express directly",
        "needs-serial-rethink": "serial dependency plus cross-group synchronisation / named barriers, or relies on forward-progress guarantees D3D12 does not make",
    },
    "counts": {
        "kernels": len(kernels),
        "total_kernel_body_loc": sum(z["approx_loc"] for z in kernels),
        "by_port": {p: len(v) for p, v in by_port.items()},
    },
    "summary_findings": {
        "no_cuda_specific_accelerators": "zero uses of fp16/half2, tensor cores/wmma/mma, dynamic parallelism, cooperative groups, clusters, cudaGraph, or texture objects. All compute is integer and float32.",
        "cub_usage": "only 3 calls, all cub::DeviceScan::ExclusiveSum in gpu_entropy.cu (lines 1800, 1815, 1822) - no CUB sort.",
        "top_porting_risks": [
            "R1: k_recon.cuh uses named barriers bar.sync 2,64 / bar.sync 3,64 (lines 128-129, 763-765) plus half-warp reduction masks (rc_eval.cuh:26-29). D3D12 has only whole-group barriers and whole-wave reductions. Only structural blocker.",
            "R2: k_recon_order.cu needs 48 KB dynamic groupshared (line 12,35) against the D3D12-guaranteed 32 KB. Fixable by lowering RC_ORDER_MAX to 4096.",
            "R3: k_entropy_win uses __nanosleep spin plus a volatile ring handoff between warps (gpu_entropy.cu:1324,1356,1394) and __match_any_sync (line 1333). D3D12 has no __nanosleep and does not guarantee forward progress for a spinning wave -> deadlock risk; WaveMatch is wave32-constrained on AMD [unverified].",
            "R4: atomicAdd(double) in lfsearch.cu (7 sites) has no FL 12_2 equivalent.",
            "R5: cub::DeviceScan::ExclusiveSum has no direct D3D12 equivalent; needs a hand-written two-pass scan.",
        ],
        "expected_performance_on_target": "40-65 MP/s (libaom speed 6 is 28.8 MP/s on the reference 16-thread CPU), i.e. 1.4-2.3x, NOT 12x. The published 12x is a 58-SM / 300 GB/s server GPU against a 16-thread CPU; the 780M has ~1/4 the compute, ~1/3.3 the bandwidth and ~1/9.7 the concurrent CTA slots.",
    },
    "kernels": kernels,
}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(doc, fh, ensure_ascii=False, indent=1)

print("wrote", OUT)
print("kernels:", len(kernels))
print("by port:", {p: len(v) for p, v in by_port.items()})
print("total body LOC:", sum(z['approx_loc'] for z in kernels))
if missing:
    print("MISSING METADATA:")
    for x in missing:
        print("  ", x)
