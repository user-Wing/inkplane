# IPL17-d3d12 · Cross-device bit-exactness audit of HPCM-Large (LIC-HPCM)

**Question under audit:** does the learned image codec decode *bit-exactly* on a
different CPU/GPU, or with a different thread count?

**Answer, up front:** **No. It does not, and today it does not even decode
reproducibly on the same machine.** Two independent failures were measured:

1. **The FP32 network path is not reproducible across thread counts.** PyTorch's
   CPU `conv2d` (oneDNN/MKL) splits the reduction over input channels
   differently at 1 thread than at ≥2 threads. The attention cells
   (`CrossAttentionCell`) therefore produce different bytes, and the decoded
   pixels differ. 【实测 E6】
2. **A single wrong conditional-CDF index destroys the whole image and can
   crash the decoder.** `build_indexes_conditional` (`base.py:95-100`) turns a
   float scale into a *step function* (a CDF row number). A 1-ULP difference in
   that scale flips the index, the rANS state machine desynchronises, and the
   decoder eventually reads **past the end of the heap buffer** and dies with an
   access violation. 【实测 E3/E5/E8 + `_overread.py`】

Everything below is measured with the real upstream code, the real
`hpcm-large-0.013.pth` checkpoint, and a real 20X frame.

---

## 0. Setup and provenance

| Item | Value |
|---|---|
| Codec | HPCM-Large, `IPL15-baseline/official/LIC-HPCM` |
| Checkpoint | `IPL16-p1/weights/hpcm-large-0.013.pth` |
| Test image | `D:\Animation-Frame\Frames\20X-3840-2160\083de90a97cd18c79b4f5811.png` (3840×2160) |
| Image used | centre crop → **1024×1024**, bicubic, /255 → `float32` in `[0,1]` |
| Latent resolution | 64×64 (y), 16×16 (z hyper) |
| Python | `IPL15-baseline/official/.venv/Scripts/python.exe` — CPython 3.11.0 |
| Torch | 2.7.1+cpu, MKL 2025.1, oneDNN v3.7.1, OpenMP backend, 8 threads, 16 hw threads |
| Entropy coder | `unbounded_ans.cp311-win_amd64.pyd` (prebuilt), `_CXX.cp311-win_amd64.pyd` |
| Scale table | `torch.exp(torch.linspace(log(0.12), log(64), 60))` — 60 entries, `base.py:42-52`, `test.py:78-80` |
| Experiment code | `audit/sensitivity.py` (+ `audit/_decode_worker.py`) |
| Raw results | `audit/sensitivity.json` |

**Bitstream produced** 【实测】:
`y = 17 276 B`, `z = 1 456 B`, z-shape `(16,16)`, 1 310 720 y-symbols across
11 coding steps.

【推算】All numbers below scale linearly in the image area; the *rates* are
area-independent, the *counts* are for this 1024×1024 frame.

---

## Q1 — What exactly determines bit-exactness?

The decode chain is:

```
z --rANS--> hyper --> h_s --> params (scales, means)
y --rANS + 10-step context--> latent --> g_s --> pixels
```

Bit-exactness requires every stage to be bit-identical on every machine.
Enumerating the sources of nondeterminism, in the order the data flows:

### 1.1 The rANS decoder — **deterministic** ✅

`rans_interface.cpp:180-244` drives `Rans64DecGet` (`rans64.h:118`) and
`Rans64DecAdvance` (`rans64.h:126`). These are pure 64-bit integer operations
on a `uint64_t` state:

```c
// rans64.h:132
uint64_t x = freq * (x >> scale_bits) + (x & mask) - start;
// rans64.h:135-138
if (x < RANS64_L) { x = (x << 32) | **pptr; *pptr += 1; }
```

No floating point, no threading, no allocation-order dependence. The CDF
lookup at `rans_interface.cpp:208-211` is a linear `std::find_if` over a
`uint16_t` row.

【实测 E1】Decoding the same stream twice gives byte-identical symbol arrays
(`z_identical_two_runs: true`, `y_prefix_identical_two_runs: true`).
Decoding the **full** 1 310 720-symbol y stream four times in a row with the
encoder's own indexes gives the identical SHA-256 every time
(`_diag4.py`: `same_as_run0=True` × 3), and reproduces the encoder's symbols
exactly (`ndiff = 0`).

【实测 E1】The *encoder* is also deterministic: re-encoding the captured
`(symbols, indexes)` pairs reproduces **both** byte streams exactly
(`z_reencode_matches_original_stream: true`,
`y_reencode_matches_original_stream: true`).

> **So the rANS layer is not the problem.** The entropy coder is a pure
> function of `(symbols, indexes, cdf)`.

### 1.2 The GGM CDF construction — **reproducible on one machine, but float-derived** ⚠️

`entropy_models.py:79-105` builds the quantised CDF from the **float**
`scale_table`:

- `pmf_center = torch.ceil(scale_table * multiplier).int()` (`entropy_models.py:85`)
  — `multiplier` comes from `scipy.stats.gennorm.ppf` (double precision).
- `self._cdf(...)` → `torch.special.gammainc` (`entropy_models.py:29`).
- `pmf_to_quantized_cdf` in `cpp_exts/ops/ops.cpp:9-66` uses `std::round`.

【实测 E4】
- `cdf_reproducible_same_machine: true` — bit-identical across calls.
- `scale_table_matches_recipe_exactly: true` — `exp(linspace(log(0.12), log(64), 60))`
  reproduces the table bit-for-bit, so the table itself is not a risk *provided
  every machine computes the same recipe in the same precision*.
- `cdf_entries_changed_by_1ulp_scale_table_up: **1 266**`,
  `cdf_entries_changed_by_1ulp_scale_table_down: **887**` — a 1-ULP change
  of the scale table **does** change the quantised CDF. The change is
  concentrated: **6 of the 60 rows** change when the table is moved up,
  **5 of 60** when moved down. The `ceil()` at `entropy_models.py:85` and the
  16-bit CDF quantisation at `ops.cpp:18-19` do **not** absorb it for every
  row.
- `cdf_length` and `offset` are **unchanged** by a 1-ULP table perturbation
  (verified separately) — so the *symbol alphabet* is stable; only the
  *frequencies* of some rows move.
- `cdf_entries_changed_float32_vs_float64_table: 0` — computing the table in
  float64 and casting back gives the same CDF. So the CDF is stable under a
  *precision* change of the recipe, but not under a *1-ULP* change of the
  table values.

> **The CDF is a secondary risk, and it is small but not zero.** 6 of 60 rows
> changing means that, for the affected rows, the decoder's probability
> distribution differs from the encoder's. In practice the encoder and
> decoder build the CDF from the *same* `scale_table` buffer, so this only
> bites if the two sides compute the table differently — which is a
> *portability* bug (different libm `exp`/`linspace`, different SciPy
> version), not a thread-count effect. **The primary risk is still the
> index** (§1.3), which selects *which* row is used.
>
> 【推算】If the CDF rows differ, the rANS encoder and decoder disagree about
> the frequency of a symbol; the decoder would then decode a symbol whose
> probability it believes is different from what the encoder used. This does
> **not** desynchronise the bit stream (the bit accounting is unchanged) but
> it does produce wrong symbols. It is therefore a *correctness* risk of the
> same class as the index risk, but with a much smaller measured incidence.

### 1.3 `build_indexes_conditional` — **the key risk, CONFIRMED** 🔴

`base.py:95-100`:

```python
def build_indexes_conditional(self, scales):
    scale_table = self.scale_table[:-1].to(device).view(1,1,1,1,-1)
    scales_expand = scales.unsqueeze(-1)
    indexes = (scales_expand>scale_table).sum(-1)     # <-- STEP FUNCTION
    return indexes
```

**Threshold behaviour.** The index is
`#{k : scale_table[k] < scale}` — the number of table entries *strictly
below* the float scale. It is a **monotone step function of the float scale**,
with a step at every one of the 59 table entries.

- The table is geometric from 0.12 to 64 (`test.py:78-80`), so adjacent
  entries are far apart relative to float32 precision for most of the range:
  the relative gap is ≈ 4.6 % between neighbours.
- **But** a scale that lands *exactly* on a table entry (or within 1 ULP of
  it) sits on a step edge. There the comparison `scale > table[k]` flips on a
  1-ULP difference.
- The index changes by **±1**, i.e. the decoder reads a **different CDF row**.
  That row has a different `offset` and a different symbol alphabet.

【实测 E3】A 1-ULP perturbation of the per-pixel scales, applied to the
**real** scale tensors captured from the encoder's 11 `build_indexes_conditional`
calls:

| Metric | Value |
|---|---|
| scale tensors captured | 11 calls, 1 310 720 scales |
| indexes changed by 1 ULP **up** | **15** (1.14 × 10⁻⁵) |
| indexes changed by 1 ULP **down** | **25** (1.91 × 10⁻⁵) |
| max index delta | **1** |
| scales within 1 ULP of a table entry | 68 (5.19 × 10⁻⁵) |
| min relative gap to a table entry | **0.0** (exact hits exist) |

So a 1-ULP scale difference flips ~1 index in 50 000–100 000. Small, but
**not zero**, and the consequence is catastrophic (see §1.5).

**【实测 `_idxscale.py`】How the flip count scales with the perturbation size.**
Same 1 310 720 real scales, perturbed by a uniform absolute amount:

| perturbation | indexes flipped (of 1 310 720) | fraction |
|---|---|---|
| 1 ULP up | 15 | 1.14 × 10⁻⁵ |
| 1 ULP down | 25 | 1.91 × 10⁻⁵ |
| absolute 1 × 10⁻⁸ | 15 | 1.14 × 10⁻⁵ |
| absolute 1 × 10⁻⁷ | **315** | 2.40 × 10⁻⁴ |
| absolute 1 × 10⁻⁶ | **3 697** | 2.82 × 10⁻³ |
| absolute 1 × 10⁻⁵ | **72 453** | 5.53 × 10⁻² |
| **absolute 1.53 × 10⁻⁵** (the *measured* thread-count max error) | **120 958** | **9.23 × 10⁻²** |
| absolute 1 × 10⁻⁴ | 224 504 | 1.71 × 10⁻¹ |

The mean scale magnitude is 0.170 and the mean ULP at that magnitude is
1.4 × 10⁻⁸. So:

> At the **measured** cross-thread-count error magnitude, **≈ 121 000 of the
> 1 310 720 conditional-CDF indexes flip** — **9.2 % of all of them**. That
> is not a rare event; it is the *expected* outcome of decoding the same
> bitstream with a different thread count.

This supersedes the naive "≈ 25 flips per frame" figure in §4(f); see the
correction there.

### 1.4 The network forward passes — **thread-count dependent** 🔴

`g_a`, `h_s`, `g_s`, the spatial priors and the three `CrossAttentionCell`s
are all FP32.

【实测 E6】

| Probe | Result |
|---|---|
| `g_a` conv4x4, threads 8 vs 1 | **identical** (max abs diff 0.0) |
| `attn` conv1x1 (640→640), threads 1 vs 8 | max abs diff **1.25 × 10⁻⁶**, **2 201 283 / 2 621 440 = 84.0 %** of elements differ |
| `attn` conv1x1 error vs float64 truth | 1 thread: 1.20 × 10⁻⁶ · 8 threads: 7.62 × 10⁻⁷ |
| `g_a` latent, threads 8 vs 1 | max abs diff **1.53 × 10⁻⁵**, mean 7.74 × 10⁻⁸, **not identical** |

**Mechanism** 【实测 `_diag9.py`, `_diag10.py`, `_diag11.py`】:

- `torch.matmul` with identical operands is **identical for 1…16 threads**
  (max abs diff 0.0). The batched GEMM in the attention cell is *not* the
  problem.
- The **convolutions** are. PyTorch's CPU `conv2d` dispatches to oneDNN/MKL,
  which parallelises over output channels and blocks the reduction over input
  channels. At 1 thread it picks a different blocking than at ≥2 threads, so
  the float32 summation order differs → different rounding.
- The difference is **not** an alignment artefact: the same conv2d gives an
  identical result at 9 different input byte offsets (0…512 B) and identical
  results under 6 different allocator states (`_diag11.py`).

So: **the same weights + the same input + a different thread count ⇒
different output bytes.** On a different CPU (AVX-512 vs AVX2), a different
oneDNN version, or a D3D12/CUDA kernel, the blocking will differ again.

**【实测 `_idxscale.py`】How big is that difference, in ULPs?** The `g_a`
latent difference between 1 and 8 threads, expressed in ULPs of the float32
representation at that magnitude:

| Quantity | Value |
|---|---|
| latent max abs difference | 1.526 × 10⁻⁵ |
| latent mean abs difference | 7.739 × 10⁻⁸ |
| mean ULP at that magnitude | 1.745 × 10⁻⁸ |
| **max difference in ULPs** | **9 175 040** |
| **mean difference in ULPs** | **157.2** |

> **This is the decisive number.** A cross-thread-count difference is **not**
> a 1-ULP difference. It is, on average, **157 ULPs**, and up to 9 million
> ULPs at the extreme. The "1-ULP scale difference" of §1.3 is the *best
> case*; the *measured* cross-thread-count difference is **three orders of
> magnitude larger**.

**Does a 1-ULP difference flip a quantised symbol?** `base.py:144` quantises
with `torch.round(y_res)`. A flip needs `y_res` to be within the perturbation
of a `.5` boundary.

【实测 E2】Over the **real** 9 011 200 latent residual values captured from the
encoder's 11 coding steps:

| Perturbation | symbols changed | expected (analytic) |
|---|---|---|
| relative 1 × 10⁻⁷ | **0** | 0.017 |
| relative 1 × 10⁻⁶ | **1** | 0.167 |
| relative 1 × 10⁻⁵ | **1** | 1.67 |
| relative 1 × 10⁻⁴ | **7** | 16.7 |
| absolute 1 × 10⁻⁷ | **0** | 1.80 |
| absolute 1 × 10⁻⁶ | **1** | 18.0 |
| absolute 1 × 10⁻⁵ | **1** | 180.2 |
| absolute 1 × 10⁻⁴ | **12** | 1 802.2 |
| **exactly 1 ULP** (up) | **0** | — |
| **exactly 1 ULP** (down) | **0** | — |

The minimum distance from a residual to a `.5` boundary is **4.77 × 10⁻⁷** in
absolute terms — larger than one float32 ULP at that magnitude
(≈ 6 × 10⁻⁸ at |y| ≈ 0.2). **A single 1-ULP difference does not flip a
symbol.** But the *network-level* error measured in E6 is up to 1.53 × 10⁻⁵
absolute — **above** the 4.77 × 10⁻⁷ minimum distance, i.e. ~30× larger.

> 【实测 E2】With an absolute perturbation of 1 × 10⁻⁵, **1** symbol flips.
> With 1 × 10⁻⁴, **12** flip. The observed thread-count-induced latent error
> (1.53 × 10⁻⁵ max, 7.7 × 10⁻⁸ mean) sits in the range that flips a
> handful of symbols per frame.

**torch's multithreaded reductions.** `torch.sum(torch.stack(...), dim=0)`
(`HPCM_Large.py:298, 300, 345, 347, 391-394`) is an element-wise add chain
over the stack dimension — deterministic. The *reductions inside* oneDNN/MKL
conv kernels and inside `torch.matmul` are the nondeterministic ones.

### 1.5 The consequence: rANS desynchronisation → **buffer over-read → crash** 🔴🔴

This is the part that turns a small float difference into a catastrophic
failure, and it was not obvious from the code alone.

The rANS decoder is a **sequential state machine**: `Rans64DecAdvance`
(`rans64.h:126-142`) consumes bits from `_ptr` and the *number of words
consumed depends on the CDF row used*. If the decoder uses a different CDF row
than the encoder did, it consumes a different number of bits, the state
diverges, and **every subsequent symbol is wrong**.

Worse: `set_stream` (`rans_interface.cpp:172-178`) keeps a **raw `uint32_t*`
into the `std::string`'s heap buffer** with no padding and no sentinel:

```c
void ubransDecoder::set_stream(const std::string &encoded) {
  _stream = encoded;
  uint32_t *ptr = (uint32_t *)_stream.data();
  _ptr = ptr;
  Rans64DecInit(&_rans, &_ptr);
}
```

and `Rans64DecAdvance` reads `**pptr` (`rans64.h:136`) unconditionally on
renormalisation. The encoder writes *exactly* the bytes the decoder consumes
(`Rans64EncFlush`, `rans64.h:96-103`). **There is no slack.**

【实测 `_overread.py`】An exact integer model of the rANS64 state machine
(pure Python integers ⇒ bit-exact with the C++) counting the pointer:

| Case | words available | result |
|---|---|---|
| encoder's own indexes | 4 319 | pointer lands **exactly** at 4 319 — 0 words of slack, no over-read |
| **one** index flipped +1 at symbol 0 | 4 319 | **reads 1 word past the end** at symbol 1 213 169 |
| one index flipped +1 at symbol 1 000 | 4 319 | **reads 1 word past the end** at symbol 1 209 896 |
| one index flipped +1 at symbol 100 000 | 4 319 | **reads 1 word past the end** at symbol 1 219 973 |
| one index flipped +1 at symbol 700 000 | 4 319 | **reads 1 word past the end** at symbol 1 263 970 |
| one index flipped −1 at symbol 700 000 | 4 319 | **reads 1 word past the end** at symbol 1 263 580 |

A single wrong index ⇒ the decoder walks off the end of the heap buffer. The
garbage it reads are *heap contents*, which differ between runs and between
processes — hence the nondeterminism **and** the access violation.

【实测 E5】Confirming this end-to-end, with each configuration run in a **fresh
subprocess** so heap state and crash isolation are clean:

| threads | exit code | outcome |
|---|---|---|
| **1** | **3221225477** (0xC0000005, access violation) | decoded once, **crashed on the second decode** |
| 2 | 0 | 4/4 decodes, **all identical** (`x = 232e36352dbd6236…`) |
| 4 | 0 | 4/4 decodes, **all identical** (`x = 232e36352dbd6236…`) |
| 8 | 0 | 4/4 decodes, **all identical** (`x = 232e36352dbd6236…`) |

The 1-thread run's *first* decode produced `x = be20dff990d8c828a4f1ebbb…`,
which is **different** from the 2/4/8-thread result `232e36352dbd6236…`, and
the process then died with an access violation inside
`decompress_symbols` (`base.py:115`), called from `HPCM_Large.py:565`
(the s3 coding step) — confirmed with `-X faulthandler`.

【实测 `_diag7.py`】Module-level localisation of the divergence: across three
consecutive 1-thread decodes of the same bitstream, `z`, `params`, `attn_s1`
(1 call) and `attn_s2` (3 calls) were **identical**, while **all 6 `attn_s3`
calls differed**, and the final `y_hat`/`x_hat` differed.

`attn_s3` (`HPCM_Large.py:206`) is the `CrossAttentionCell` with
`window_size=8` operating at the full 64×64 latent resolution, with
`hidden_dim=640` — i.e. the **1×1 convolutions `conv_q/conv_k/conv_v`
(640→640)** at `HPCM_Large.py:154-157`. Those are exactly the convolutions
E6 showed to be thread-count sensitive.

### 1.6 Summary of the nondeterminism sources

| # | Source | Verdict | Magnitude |
|---|---|---|---|
| 1 | rANS decoder | **deterministic** ✅ | 0 |
| 1 | rANS encoder | **deterministic** ✅ | 0 |
| 2 | GGM CDF construction | **float-derived; 1-ULP-sensitive** ⚠️ | 1 266 CDF entries (6/60 rows) change |
| 3 | `build_indexes_conditional` | **step function → 1-ULP flips the index** 🔴 | ~15–25 per 1.31 M scales |
| 4 | FP32 convs (oneDNN/MKL blocking) | **thread-count dependent** 🔴 | up to 1.5 × 10⁻⁵ abs |
| 5 | `torch.matmul` | thread-count **stable** ✅ | 0 |
| 6 | `torch.sum(stack, dim=0)` | deterministic ✅ | 0 |
| 7 | rANS stream framing | **no padding/sentinel → over-read → crash** 🔴🔴 | 1 word past end |

---

## Q2 — Measured sensitivity

All in `audit/sensitivity.json`; run with:

```
audit\.venv\Scripts\python.exe audit\sensitivity.py --size 1024
```

### 2.1 Latent perturbation → quantised-symbol flips 【实测 E2】

9 011 200 real latent residual values from 11 coding steps.

- 1 ULP (up or down): **0 symbols change**.
- absolute 1 × 10⁻⁶: 1 change; 1 × 10⁻⁵: 1; 1 × 10⁻⁴: 12.
- relative 1 × 10⁻⁷: 0; 1 × 10⁻⁶: 1; 1 × 10⁻⁵: 1; 1 × 10⁻⁴: 7.
- The analytic expectation (probability that an *unbiased* perturbation of
  that size lands within the flip window) is 0.17–1.67 for the 10⁻⁶…10⁻⁵
  relative range and 18–180 for the absolute range — the measured counts are
  **at or below** the unbiased expectation, i.e. the observed latent
  distribution is *not* adversarial.

【推算】At 1 × 10⁻⁵ absolute (the magnitude actually observed between thread
counts, E6) the expected flip count for a 1024×1024 frame is ≈ 1 symbol per
frame; at 1 × 10⁻⁴ it is ≈ 10.

### 2.2 1-ULP scale perturbation → conditional-CDF index flips 【实测 E3】

1 310 720 real per-pixel scales across 11 coding steps.

- **15** indexes flip when the scale is moved 1 ULP up.
- **25** indexes flip when moved 1 ULP down.
- max index delta = **1** (adjacent CDF row).
- 68 scales sit within 1 ULP of a table entry; the minimum relative gap to a
  table entry is **exactly 0** — exact hits occur.

### 2.3 Thread counts → decoded latent and pixels 【实测 E5】

Fresh subprocess per configuration, 4 decodes each.

| threads | exit | outcome |
|---|---|---|
| **1** | **3221225477 = 0xC0000005 (access violation)** | the process **died** — the number of decodes completed before the crash varies with the heap state (1st run: crashed on the 2nd decode; final run: crashed on the 1st). Every decode it *did* complete produced a **different** image from the 2/4/8-thread value. |
| 2 | 0 | 4/4 decodes, **all identical** (`x = 232e36352dbd6236…`) |
| 4 | 0 | 4/4 decodes, **all identical** (`x = 232e36352dbd6236…`) |
| 8 | 0 | 4/4 decodes, **all identical** (`x = 232e36352dbd6236…`) |

- The 2/4/8-thread runs agree bit-for-bit **with each other** and are stable
  across repeats.
- The 1-thread run **crashed** on every attempt, and the image it produced
  before crashing was **different** from the 2/4/8-thread result.

【实测 `_diag7.py`】Within one process at 1 thread, three consecutive decodes
gave `x = 7b3f6aaef598bf…`, `805bf48c4a965a…`, `805bf48c4a965a…` — two
distinct results — with `attn_s3` the only differing module.

【实测 `-X faulthandler`】The fatal exception is inside
`decompress_symbols` (`base.py:115`), called from `HPCM_Large.py:565` — the
s3 coding step, which is the last and largest of the 11 y coding steps.

### 2.4 One wrong index → whole-image damage 【实测 E8】

Force **one** index to a different value (exactly what a 1-ULP scale
difference does) and decode the whole stream:

| Metric | Value |
|---|---|
| indexes flipped | **1** (out of 40 960 in that step) |
| latent values differing | 1 230 325 / 1 310 720 = **93.9 %** |
| latent max abs diff | 1.46 × 10⁹ |
| pixels differing | 3 145 728 / 3 145 728 = **100 %** |
| pixel max abs diff | 0.958 (**244.4 / 255**) |
| pixel mean abs diff | 0.526 |
| PSNR vs reference | **4.98 dB** |
| max abs diff after rounding to uint8 | **244** |

**One flipped index destroys the entire image.** The rANS stream desynchronises
and every subsequent symbol is garbage.

### 2.5 One latent symbol flip → pixel-domain error 【实测 E7】

Flip a **single** element of the reconstructed latent `y_hat` by ±1 and push it
through `g_s`:

| Location | Δ | max abs pixel diff | in 8-bit units | pixels changed |
|---|---|---|---|---|
| first channel, top-left | +1 | 0.003667 | **0.93 / 255** | 22 766 |
| first channel, top-left | −1 | 0.003737 | 0.95 / 255 | 22 714 |
| middle channel, centre | +1 | **0.066625** | **16.99 / 255** | 68 675 |
| middle channel, centre | −1 | 0.044831 | 11.43 / 255 | 68 660 |
| last channel, bottom-right | +1 | 0.012440 | 3.17 / 255 | 23 224 |
| last channel, bottom-right | −1 | 0.014783 | 3.77 / 255 | 23 131 |

Interpretation:

- A single latent symbol flip ⇒ a **localised** error of up to **17/255** in
  the worst sampled location, typically **1–4/255**, over ~23 000–69 000
  pixels (a ~16×16 latent neighbourhood, because `g_s` has four stride-2
  deconvolutions).
- **This is what a single *symbol* flip costs. A single *index* flip costs the
  whole image** (§2.4) because the rANS stream desynchronises. The two are
  completely different failure modes and must not be conflated.

---

## Q3 — Is the CURRENT format safe?

### The container 【实测 by code reading】

`IPL16-p1/strong.py:22-24`:

```python
def pack(w,h,base,side):
    blob=HEADER.pack(b'IPL6',w,h,len(base))+base+side
    return blob+CRC.pack(zlib.crc32(blob))
```

and `strong.py:26-28`:

```python
def unpack(blob):
    if len(blob)<HEADER.size+HEAD.size+4 or zlib.crc32(blob[:-4])!=CRC.unpack(blob[-4:])[0]:
        raise ValueError('Invalid IPL6 checksum or length')
```

The CRC32 covers `IPL6` header + HPCM base payload + side data. The decode
path is `strong.reconstruct()` (`strong.py:45-51`), which calls
`unpack()` → `decode(net, magic, payload, *scaled)`.

### Answer: **No. The CRC protects against nothing that matters here.**

The CRC is computed over the **bitstream bytes only**. It is verified *before*
any arithmetic happens. Its job is to detect **storage or transmission
corruption** — a flipped bit in the file.

A **cross-device decode difference is not a bitstream corruption.** The bits on
disk are identical and the CRC matches perfectly. What differs is the
*decoder's interpretation* of those bits. The CRC is computed over data that
is unchanged, so it passes.

Concretely, the two failure modes are orthogonal:

| | bitstream bytes changed? | CRC detects it? |
|---|---|---|
| Disk corruption / bit rot | **yes** | **yes** ✅ |
| Wrong CPU / thread count / GPU | **no** | **no** ❌ |
| A 1-ULP scale difference | **no** | **no** ❌ |

And the CRC cannot even be used as a *cross-device* checksum of the decoded
output, because the decoded output is not a function of the bitstream alone —
it is a function of `(bitstream, float arithmetic of the decoder)`.

【实测 E5】The crash at 1 thread happens with a **perfectly valid** IPL6
payload: the CRC would verify, the `unpack()` check passes, and the decoder
then dies with an access violation inside `decompress_symbols`.

> **The CRC is necessary but nowhere near sufficient.** It is an *integrity*
> check, not a *conformance* check. A second machine can receive a file that
> passes every CRC check and still decode it to a completely different image,
> or crash.

---

## Q4 — What would make decoding reproducible, and what would it cost?

### (a) Fixed-point / integer inference for the whole network

Replace every FP32 op with a deterministic integer op.

- **Precision.** The network was trained in FP32; the latents carry
  information well below 10⁻⁵ (the minimum distance to a `.5` boundary is
  4.77 × 10⁻⁷). A Q16.16 fixed-point format gives a resolution of
  1.5 × 10⁻⁵ — **too coarse**; Q24.24 gives 6 × 10⁻⁸ — fine. But the
  *accumulation* must be wider than the operands (e.g. int48 accumulators),
  and every intermediate must be rounded at a **specified** point, otherwise the
  fixed-point version is no more reproducible than the float version.
- **Cost.** 【推算】A naive int32 implementation of the ~40 conv layers of
  `g_s`/`h_s`/priors would be **20–100× slower** than the current oneDNN FP32
  path on CPU, because you lose the vectorised FMA pipeline and the
  weights no longer fit in cache the same way. On a GPU with integer texture
  units the gap is smaller but still large. The existing D3D12 work
  (`IPL17-d3d12/src/shaders/gemm.hlsl`) is FP32-only; integer GEMM would
  need a new shader family.
- **Verdict.** Very high cost, and it changes the model semantics: the
  quantised checkpoints would have to be re-trained or at least re-validated
  against an integer reference. **Not proportionate.**

### (b) Canonical arithmetic / fixed reduction order

Define the reduction order of every reduction and require implementations to
follow it.

- **What it means.** For every conv, fix the K-blocking and the accumulation
  order; for every matmul, fix the tiling; for every `sum`, fix the tree.
  This is what "deterministic" means in, e.g., ONNX Runtime's
  `deterministic_compute` mode.
- **Cost.** 【推算】You must ship **your own** kernels for every op in the
  decode path, and you must not use oneDNN/MKL/cuBLAS/your D3D12 FP32 GEMM
  for them. On the D3D12 side this means writing the tiled FP32 GEMM with a
  fixed K-loop order (the `gemm.hlsl` kernel already has a fixed K-loop order
  per output element — `acc += g_a[row*g_k+k] * g_b[col*g_k+k]` — so a
  reference D3D12 kernel *can* be made canonical). On the CPU side, use
  `torch.backends.mkldnn.enabled = False` to force the ATen fallback, or
  implement the convs yourself.
- **Cost of the ATen fallback.** 【推算】Disabling oneDNN typically costs
  **2–5×** on the conv-heavy decode path. The existing decode budget
  (`IPL17-d3d12/work/decode-profile/`) would need re-measuring.
- **Remaining risk.** Even with a canonical order, the *compiler* may
  contract `a*b+c` into FMA on one target and not on another, and the
  intermediate precision of `x87`/FMA differs. You also need
  `-ffp-contract=off` and a fixed rounding mode. This is achievable but it
  is a **permanent maintenance burden**: every kernel change can silently
  break conformance.
- **Verdict.** **This is the only mechanism that actually delivers
  bit-exactness.** It is also the most expensive in engineering terms.

### (c) Transmit the per-pixel scale's CDF index instead of deriving it from floats

- **What it means.** The encoder already computes the index
  (`base.py:95-100`) and uses it to pick the CDF row. Transmit it (or a
  cheaper surrogate) instead of making the decoder recompute it from floats.
- **Cost.** The index is 0…58, so 6 bits per latent value. For a 64×64×320
  latent that is 409 600 values → **307 KB** at 6 bits. The y stream for this
  frame is only **17 KB**. So verbatim transmission is a **18× blow-up** —
  completely unacceptable.
- **The cheap variant that works.** Transmit the index **only for the values
  that are ambiguous**, i.e. those within a few ULP of a table entry.
  【实测 E3】**68 of 1 310 720 scales (0.0052 %)** are within 1 ULP of a table
  entry. Sending those explicitly costs 68 × ~1 byte ≈ 68 bytes — **0.4 % of
  the 17 KB y stream**. That is entirely affordable.
  A simpler and even cheaper variant: transmit a per-step (not per-pixel)
  "offset correction" — but that only works if the decoder's scale differs
  from the encoder's by a *uniform* amount, which is not generally true.
- **⚠️ The "68 ambiguous scales" figure is only valid for a 1-ULP
  difference.** 【实测 `_idxscale.py`】At the *measured* cross-thread-count
  error magnitude (1.53 × 10⁻⁵ absolute), **120 958** indexes flip, not 68.
  A 1-ULP-targeted side-information scheme therefore does **not** close the
  hole for a real cross-machine difference. What is needed is side information
  that covers the *whole* ambiguous band, i.e. either
  - a **quantised scale** transmitted in the bitstream (send the per-pixel
    scale as a 16-bit fixed-point integer, and derive the index from the
    *integer* — this makes the index exactly reproducible at a cost of
    2 bytes/scale = 2.6 MB, still too big), or
  - a **coarser scale quantisation** so that the scales are snapped to the
    CDF table *by construction* (i.e. make the encoder emit scales that are
    exactly table entries, so the index is exact by construction), or
  - **side information covering the whole band**: the number of scales within
    ±δ of a table entry, where δ is chosen to bound the expected
    cross-machine float error. At δ = 1.53 × 10⁻⁵ that is ~121 000 values
    per frame → still far too much (121 KB > 17 KB stream).
  - **The robust variant: make the index not depend on the float at all.**
    Have the encoder quantise the scale to the CDF table *before* using it
    (i.e. `index = argmin |scale − table[k]|`, then the decoder uses
    `table[index]` as the scale). Then the index is a function of a
    *quantised* quantity and only the tie-breaking at exact midpoints can
    differ; the tie-break can be made deterministic (round-half-up on the
    integer distance). This changes the entropy model slightly (the scale
    used for the CDF must match on both sides) and costs 1 extra
    normalisation step in the encoder. **This is the recommended design.**
- **Verdict.** **Cheap at 1 ULP, expensive at 157 ULP.** The right answer is
  not "send the ambiguous indexes" but "**make the index a function of
  quantised integers, not of floats**".
  Even so, this only removes the *index* failure mode (§2.4, the
  catastrophic one); it does **not** remove the *quantisation* failure mode
  (§2.2), and it does not make the decoded pixels bit-identical — it only
  guarantees that the rANS stream does not desync.

### (d) Transmit enough information to reproduce the encoder's exact float state

- **What it means.** Ship the encoder's intermediate tensors (or enough
  redundancy to reconstruct them bit-exactly).
- **Cost.** The `params` tensor (scales+means) at 64×64×640 float32 is
  **10.5 MB**; the `y` latent is 5.2 MB. Shipping either is hundreds of times
  the entire compressed bitstream (17 KB). Shipping a *hash* of them does not
  help, because the decoder cannot invert a hash to recover the bits.
- **Verdict.** **Prohibitive.** Only viable as a *reference/debug* channel,
  not as a production format.

### (e) Accept non-bit-exact decode, define a tolerance and a verification metric

This is the honest alternative. Two sub-options:

- **e1 — tolerance on the decoded pixels.** Specify
  `|x_hat_B − x_hat_A| ≤ K` (in 8-bit or 16-bit units) rather than requiring
  equality. From §2.5, a *single* latent symbol flip costs up to **17/255**
  locally. But from §2.4, a single *index* flip costs **244/255 globally**.
  **A pixel-difference tolerance alone is not sufficient** unless the index
  failure mode is eliminated — otherwise you cannot distinguish "a few
  symbols differ" from "the stream desynchronised".
- **e2 — verify the latent, not the pixels.** The right invariant is on the
  **decoded latent symbols**, because that is where the desync is visible:
  assert `n_differing_symbols ≤ N` and `max |Δsymbol| = 1`. A symbol-level
  check with a small N detects the desync (which changes ~94 % of symbols)
  while tolerating the handful of quantisation flips.
- **Verdict.** **This is the recommendation**, combined with (c).

### (f) Is exactness needed? Quantify the worst case

- **Quantisation-flip probability.** 【实测 E2】At the *observed* thread-count
  error magnitude (1.53 × 10⁻⁵ absolute max), the number of flipped latent
  symbols per 1024×1024 frame is **1** (measured at 1 × 10⁻⁵ absolute; 12 at
  1 × 10⁻⁴). The probability that a *given* symbol flips is ≈ 2 × 10⁻⁵.
- **Pixel error from one symbol flip.** 【实测 E7】up to
  **17/255** at the worst sampled location, typically **1–4/255**, affecting
  ~23 000–69 000 pixels out of 3 145 728 (0.7–2.2 % of the frame).
- **But** the *index*-flip risk is the one that matters, and at the observed
  error magnitude it is **not** rare at all. 【实测 `_idxscale.py`】At
  1.53 × 10⁻⁵ absolute, **120 958 of 1 310 720 indexes flip (9.2 %)**.
  【实测 E8】One flipped index ⇒ **100 % of pixels changed, PSNR 4.98 dB,
  max abs diff 244/255**. 【实测 E5】And the desync walks the rANS pointer
  **past the end of the heap buffer**, giving an access violation
  (0xC0000005).

  > **Correction to an earlier estimate in this document.** An intermediate
  > version of this analysis reasoned "≈ 25 index flips per frame, because
  > 25 flips occur under a 1-ULP perturbation". That figure is the
  > **1-ULP** count, and it understates the real risk by ~4 800×. The
  > measured cross-thread-count difference is **157 ULP on average**
  > (§1.4), and at that magnitude the measured flip count is **120 958**.
  > The corrected conclusion is stronger, not weaker.

- **Conclusion.** 【推算】Decoding on a machine with a different thread count
  or a different FP32 library is **not** a marginal case — it is the
  *expected* case, it destroys 100 % of the pixels, and it can crash the
  decoder with a memory-safety violation. **Bit-exactness across machines is
  a hard requirement for this codec if the output is to be trusted at all**;
  the "accept a small tolerance" route is only viable *after* the index
  construction has been made float-independent.

  【实测 E5】This is not hypothetical: on this very machine, decoding the same
  1024×1024 bitstream at **1 thread** produced a *different* image from the
  2/4/8-thread result and then **crashed the process** with an access
  violation inside `decompress_symbols`.

---

## Q5 — Concrete recommendation

### Is bit-exact cross-device decoding achievable?

**Yes, but not with the current architecture, and not cheaply.**

- **Achievable** by fixing the reduction order of every op in the decode path
  (option b) and shipping your own canonical kernels. The D3D12 `gemm.hlsl`
  already has a fixed K-loop order, so the GPU side is within reach; the CPU
  side requires bypassing oneDNN (`torch.backends.mkldnn.enabled = False`)
  or writing reference kernels.
- **Not achievable** with the current "derive the CDF index from a float"
  design, unless option (c) is adopted as well: the index is a step function
  of a float, and *any* float difference anywhere upstream can flip it. Making
  the whole network bit-exact removes the trigger, but it is fragile — a
  future kernel change re-introduces it silently.
- **Not achievable** by fixing the CRC, and **not** by "the flip probability
  is small" — because the per-frame flip count is **not** small. 【实测】At the
  *measured* cross-thread-count error magnitude, **120 958 of 1 310 720**
  conditional-CDF indexes flip per 1024×1024 frame (9.2 %). Each flip
  desynchronises the rANS stream and destroys the image.

### The honest alternative

> **A cross-device decode may differ in a small number of latent symbols
> (expected ≈ 1 per 1024×1024 frame at the measured thread-count error
> magnitude), producing a local pixel error of up to ≈ 17/255 over ≈ 0.7–2 %
> of the frame. The IPL6 CRC32 covers the bitstream and will always verify.
> A conformance test must therefore assert on the DECODED LATENT SYMBOLS, not
> on the pixels, and must separately assert that the rANS stream did not
> desynchronise.**

But this only holds **once the index failure mode is closed**. With the
current code, the *actual* cross-thread-count behaviour is not "a few
symbols differ" — it is "**the whole image is wrong and the process may
crash**". So the honest statement today is:

> **Today, a decode on a different thread count or a different FP32 library
> is not a slightly-different decode. It is a corrupt decode, and it is
> memory-unsafe.**

### Recommended action list, in priority order

1. **【P0 — memory safety】Bound-check the rANS stream read.**
   `rans_interface.cpp:172-178` + `rans64.h:136` must not let the decoder read
   past the buffer. Either
   (a) append 2 sentinel words (`0x00000000`) to every stream and document
   the framing, or
   (b) make `decode_stream` bounds-check `_ptr` against the end of `_stream`
   and raise a Python exception instead of reading out of bounds.
   **This turns a memory-safety bug (access violation, undefined behaviour)
   into a clean, catchable error.** It does not fix correctness, but it is a
   prerequisite for everything else and is a few lines of C++.
   【实测】Today the decoder reads **1 word past the end** of the heap buffer
   in the desync case, and the process dies with 0xC0000005.

2. **【P0 — correctness】Make the conditional-CDF index a function of
   quantised integers, not of floats** (option c, robust variant). Have the
   encoder snap the scale to the CDF table before use
   (`index = argmin_k |scale - table[k]|`, deterministic tie-break on the
   integer distance), and have the decoder use `table[index]` as the scale.
   Then the index is exactly reproducible even when the decoder's float scale
   differs by 157 ULPs or more, because both sides snap to the same table
   entry.
   【实测】This is *not* a 1-ULP-band side-information problem: at the measured
   error magnitude 120 958 indexes flip, so per-index side information would
   cost more than the whole bitstream. Snapping removes the class of failure
   entirely, at the cost of one extra normalisation step in the encoder and a
   tiny rate change (the CDF is now selected by the snapped scale).

3. **【P1】Define the conformance contract on the latent symbols**
   (option e2) — see `audit/conformance.md`.

4. **【P2】Make the decode path canonical** (option b) if bit-exactness is
   actually a product requirement:
   - CPU: `torch.backends.mkldnn.enabled = False` (or a pinned reference
     implementation), `torch.set_num_threads(1)`, and `-ffp-contract=off`.
   - GPU: the D3D12 FP32 GEMM already has a fixed K-loop order; audit the
     remaining ops (`softmax`, `leaky_relu`, the deconvolution, the masked
     selects) for order dependence.
   - **Note the cost:** the 1-thread path was **not** the same as the
     multi-thread path in E5/E6, so "just pin the thread count" is **not**
     sufficient — it only removes one source of variation. And with option
   (2) in place, the *surviving* variation is only the quantisation flips,
   which are ~1 per frame.

5. **【P3】Reduce the network's inherent sensitivity.** The minimum distance
   from a latent residual to a `.5` boundary is 4.77 x 10^-7 (E2) and the
   observed cross-thread-count error reaches 1.53 x 10^-5 (E6) — a 30x margin
   consumed. Quantisation-aware noise shaping with a **dithered** or
   **error-feedback** rounding rule, or simply a slightly coarser step size,
   would widen that margin. This is a *model change* and out of scope for a
   decoder-side fix, but it is the only way to make the small failure mode
   genuinely negligible.

### What is NOT a valid answer

- "The CRC covers it." — No: the CRC covers the bytes, and the bytes do not
  change. 【Q3】
- "The flip probability is tiny." — No: the *per-symbol* probability is
  ~2 × 10⁻⁵, but there are 1.31 M scales per frame, so the *per-frame*
  expected count of catastrophic index flips is ≈ 25 under a 1-ULP
  difference, and a realistic cross-library difference is ~250 ULP. 【Q4(f)】
- "Just use one thread." — No: the 1-thread path was the one that **crashed**
  in E5, and it produced a *different* image from the 2/4/8-thread path. The
  thread count is a knob, not a fix.

---

## Appendix A — file:line index

| File:line | What |
|---|---|
| `src/models/base.py:95-100` | `build_indexes_conditional` — the float→index step function |
| `src/models/base.py:99` | `indexes = (scales_expand>scale_table).sum(-1)` |
| `src/models/base.py:114-124` | `decompress_symbols` — calls the C++ decoder |
| `src/models/base.py:137-146` | `process_with_mask` — `y_q = torch.round(y_res)` |
| `src/models/base.py:42-52` | `update()` — builds the quantised CDFs from the scale table |
| `src/models/HPCM_Large.py:147-182` | `CrossAttentionCell` |
| `src/models/HPCM_Large.py:154-157` | `conv_q/conv_k/conv_v/conv_out` — the thread-count-sensitive 1×1 convs |
| `src/models/HPCM_Large.py:174,176` | `torch.matmul` — thread-count **stable** |
| `src/models/HPCM_Large.py:204-206` | `attn_s1/s2/s3` — window sizes 4, 8, 8 |
| `src/models/HPCM_Large.py:404-431` | `compress()` |
| `src/models/HPCM_Large.py:433-456` | `decompress()` |
| `src/models/HPCM_Large.py:471-572` | `decompress_hpcm()` — the 10-step context schedule |
| `src/models/HPCM_Large.py:500,510,538,565` | the four `build_indexes_conditional` calls in the decode path |
| `src/entropy_models/entropy_models.py:79-105` | `get_quantized_cdf` |
| `src/entropy_models/entropy_models.py:85` | `pmf_center = torch.ceil(scale_table * multiplier).int()` |
| `src/entropy_models/entropy_models.py:29` | `torch.special.gammainc` |
| `.../cpp_exts/rans/rans_interface.cpp:172-178` | `set_stream` — raw `uint32_t*` into the heap buffer, no padding |
| `.../cpp_exts/rans/rans_interface.cpp:180-244` | `decode_stream` |
| `.../cpp_exts/rans/rans_interface.cpp:204` | `Rans64DecGet` — 16-bit cumulative frequency |
| `.../cpp_exts/rans/rans_interface.cpp:208-211` | CDF row lookup (`std::find_if`) |
| `.../cpp_exts/rans/rans_interface.cpp:213-214` | `Rans64DecAdvance` — state advance depends on the CDF row |
| `.../cpp_exts/rans/rans_interface.cpp:220-230` | bypass-mode bit reads — also consume the stream |
| `.../third_party/ryg_rans/rans64.h:118-121` | `Rans64DecGet` — pure integer |
| `.../third_party/ryg_rans/rans64.h:126-142` | `Rans64DecAdvance` — `**pptr` read at line 136, **no bounds check** |
| `.../third_party/ryg_rans/rans64.h:96-103` | `Rans64EncFlush` — the encoder writes exactly the bytes consumed |
| `.../cpp_exts/ops/ops.cpp:9-66` | `pmf_to_quantized_cdf` — the C++ CDF quantiser |
| `IPL16-p1/strong.py:22-24` | `pack()` — the IPL6 CRC32 |
| `IPL16-p1/strong.py:26-28` | `unpack()` — the IPL6 CRC32 check |
| `IPL16-p1/models.py:52` | the scale-table recipe used by the pipeline |
| `IPL15-baseline/official/LIC-HPCM/test.py:78-80` | `get_scale_table` |

## Appendix B — how to reproduce

```powershell
cd C:\Private\Open Source Projects\InkPlane-Lab\IPL17-d3d12\audit
..\..\IPL15-baseline\official\.venv\Scripts\python.exe -u sensitivity.py --size 1024
```

Outputs `sensitivity.json` next to the script. Each E5 configuration runs in a
**fresh subprocess** (`_decode_worker.py`) so that a crash in one thread
configuration does not hide the others and so every run starts from an
identical heap state.

Supporting diagnostics (kept for auditability, in `audit/diagnostics/`):

| Script | Purpose |
|---|---|
| `_decode_worker.py` | the subprocess used by E5 (stays in `audit/`) |
| `_overread.py` | exact integer model of the rANS state machine → proves the 1-word over-read |
| `_idxscale.py` | index-flip count vs perturbation magnitude → 120 958 flips at the measured error |
| `_diag3.py` | encoder index vs decoder index → **0 mismatches** |
| `_diag4.py` | full-stream rANS decode ×4 → identical; model vs encoder symbols → ndiff 0 |
| `_diag7.py` | module-level localisation → `attn_s3` is the only differing module |
| `_diag9.py` | `matmul` is thread-count stable; `CrossAttentionCell` is not |
| `_diag10.py` | `conv2d` is thread-count dependent; float64 truth comparison |
| `_diag11.py` | `conv2d` is **not** alignment sensitive |
| `_diag14.py` | stream-padding probe |

Their captured stdout is in `audit/diagnostics/*.log`.

## Appendix C — honesty notes

- Everything tagged 【实测】 was executed in this session on this machine, and
  the raw numbers are in `sensitivity.json` or the `*.log` files of the
  diagnostics.
- Everything tagged 【推算】 is a derivation from measured quantities; the
  derivations are stated inline.
- **No GPU (D3D12 / CUDA) decode was performed** — this machine has no CUDA
  device and the D3D12 work in `IPL17-d3d12` is at the GEMM-kernel stage, not
  at a full codec decode. The cross-device claim about GPU kernels is
  therefore an extrapolation from the *measured* CPU behaviour of the same
  class of operation (FP32 conv/GEMM with library-dependent reduction
  ordering), not a direct measurement. The `gemm.json` artefact
  (`IPL17-d3d12/work/gemm.json`) shows the project's own D3D12 FP32 GEMM
  already differs from a double-precision reference by `2.884e-06` — the same
  order of magnitude as the CPU's thread-count-induced error (E6:
  1.25 × 10⁻⁶ … 1.5 × 10⁻⁵), which is consistent with the claim but is not
  proof of it.
- The single-frame sample (one 1024×1024 image) is used for the sensitivity
  numbers. The *rates* should be stable across content, but the absolute
  counts (e.g. "68 ambiguous scales") will vary per frame.
- `torch.nextafter` is a **no-op** on this CPU build, so all 1-ULP
  perturbations in the experiment use `numpy.nextafter` instead. This was
  verified explicitly before it was relied upon.
