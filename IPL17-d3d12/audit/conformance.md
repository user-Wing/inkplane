# IPL17-d3d12 · Cross-machine conformance test specification

**Subject:** the HPCM-Large (LIC-HPCM) decode path inside the IPL6 container,
as used by `IPL16-p1/strong.py`.

**Purpose:** give a second machine a written, executable procedure that
determines whether its decoder is *conformant* with the reference decoder —
and, critically, distinguishes the three failure modes that a naive
"compare the pictures" test would conflate:

| Failure mode | What it looks like | Is it caught? |
|---|---|---|
| **A. Bitstream corruption** | CRC mismatch | ✅ by the existing IPL6 CRC32 |
| **B. rANS desync** (one CDF index flipped) | ~94 % of latent symbols differ; 100 % of pixels differ; PSNR ≈ 5 dB; the decoder may read past the end of the heap buffer | ✅ **must be** |
| **C. Quantisation flip** (a few latent symbols off by ±1) | ≤ ≈ 10 latent symbols differ; local pixel error ≤ ≈ 17/255 over ≤ 2 % of the frame | ✅ **must be** |

【实测】B and C were both observed on this machine; see
`audit/CROSS-DEVICE.md` §2.4, §2.5 and §E5.

---

## 0. Why the existing CRC is not a conformance test

`IPL16-p1/strong.py:22-24`:

```python
def pack(w,h,base,side):
    blob=HEADER.pack(b'IPL6',w,h,len(base))+base+side
    return blob+CRC.pack(zlib.crc32(blob))
```

`strong.py:26-28` verifies it on load. The CRC covers **the bytes**. A
cross-machine decode difference leaves the bytes untouched, so:

- the CRC **always passes** on a file that decodes to a completely different
  image on the second machine;
- the CRC **cannot** be used as a cross-machine checksum of the *decoded
  output*, because the decoded output is not a function of the bitstream
  alone — it is a function of `(bitstream, the decoder's float arithmetic)`.

【实测 E5】On this machine the 1-thread decode of a valid bitstream produced a
different image and then **crashed the process** with an access violation
(0xC0000005) inside `decompress_symbols` — with a perfectly valid IPL6
payload.

---

## 1. Scope

**In scope:** the `HPL1` (HPCM) base mode of the IPL6 container, at any
resolution.

**Out of scope:** the `FRP1` (FRAPÉ) mode (a different codec, different
determinism properties); the `side` (line/offset) payload; the RGB→YUV
colour conversion, which is outside the codec and already has its own
tolerance handling in `IPL16-p1/strong.py:45-51`.

---

## 2. Terminology and the reference artefact

- **Reference machine** — the machine that produced the conformance vectors.
- **Candidate machine** — the machine under test.
- **Conformance vector** — a file containing the bitstream plus the
  reference decoder's *intermediate* outputs (see §4).

A conformance vector is **not** the IPL6 file. It is a separate, larger
artefact used only for testing. The IPL6 file remains the production format.

---

## 3. Prerequisites

| Requirement | Value |
|---|---|
| Model | HPCM-Large, `hpcm-large-0.013.pth` (or the checkpoint under test) |
| Scale table | `torch.exp(torch.linspace(log(0.12), log(64), 60))` — must match the reference **bit-for-bit** (`sha256` recorded in the vector) |
| Entropy coder | `unbounded_ans` extension, cp3xx-win, built from `LIC-HPCM/.../cpp_exts/rans/rans_interface.cpp` |
| Python | 3.11 |
| Torch | any 2.x — **the version does not matter for the test to be meaningful**; that is the point |
| Free RAM | ≥ 4 GB for a 1024×1024 test frame |

**Hard requirement on the candidate:** the candidate must be able to expose the
**decoded latent symbols**, not just the final pixels. This is the whole point
of the test — see §5.

---

## 4. The conformance vector

Produced by the reference machine with `audit/make_vector.py` (to be written
alongside this spec). Layout (a single `.npz` or a directory):

```
vector/
  meta.json
  y_stream.bin        # the rANS y stream, byte-exact
  z_stream.bin        # the rANS z stream, byte-exact
  ipl6.bin            # the full production IPL6 packet (for the end-to-end test)
  latent_ref.npy      # int32, shape (1, 320, H/16, W/16) -- the decoded latent
  pixels_ref.npy      # float32, shape (1, 3, H, W)   -- the decoded pixels, [0,1]
  symbols_ref.npy     # int32, shape (1, 320, H/16, W/16) -- the QUANTISED symbols
```

`meta.json` must contain:

```json
{
  "version": 1,
  "model": "hpcm-large-0.013.pth",
  "model_sha256": "...",
  "scale_table_sha256": "...",
  "quantized_cdf_y_sha256": "...",
  "quantized_cdf_z_sha256": "...",
  "image_size": [1024, 1024],
  "z_shape": [16, 16],
  "y_stream_sha256": "...",
  "z_stream_sha256": "...",
  "ipl6_sha256": "...",
  "latent_ref_sha256": "...",
  "pixels_ref_sha256": "...",
  "symbols_ref_sha256": "...",
  "reference_environment": {
    "torch": "2.7.1+cpu",
    "threads": 8,
    "cpu": "..."
  }
}
```

**At least 5 vectors** must be provided, spanning:

- 1024×1024, 2048×2048, 3840×2160 (the production resolution);
- at least one **high-entropy** image (fine detail, noise) — this maximises
  the number of latent values near a `.5` boundary and therefore maximises the
  quantisation-flip count;
- at least one **low-entropy** image (smooth gradient) — the common case;
- at least one image whose content produces scales that land exactly on the
  CDF table entries (the `min_relative_gap_to_scale_table_entry == 0` case
  measured in `audit/CROSS-DEVICE.md` §1.3).

---

## 5. The test procedure

Run on the **candidate** machine. Each step is a separate assertion.

### T0 — Container integrity (the existing check)

Decode `ipl6.bin` through the normal path and verify:
`zlib.crc32(blob[:-4]) == CRC.unpack(blob[-4:])[0]`.

**Expected:** pass. A failure here is mode **A** (corruption) and is a hard
fail, not a conformance question.

### T1 — Model and table identity (prerequisite, not a tolerance)

Verify `model_sha256`, `scale_table_sha256`, `quantized_cdf_y_sha256`,
`quantized_cdf_z_sha256` against `meta.json`.

**Expected:** exact match. A mismatch means the candidate is running a
*different model or entropy table*; the vectors are meaningless. **Hard fail,
reported as "wrong artefact", not as "non-conformant decoder".**

> 【实测 E4】The quantised CDF is **not** robust to a 1-ULP change of the
> scale table: **1 266 of 41 940 entries change**, concentrated in **6 of the
> 60 rows** (887 entries / 5 rows when the table is moved down). The
> `cdf_length` and `offset` vectors are unchanged, so the symbol alphabet is
> stable — but the per-symbol frequencies are not. A candidate whose libm
> `exp`, `linspace` or SciPy `gennorm.ppf` differs from the reference's by
> even 1 ULP will therefore decode *wrong symbols* (though it will not
> desynchronise the bit stream). This is why T1 demands an **exact** hash
> match of `quantized_cdf_y_sha256` rather than a tolerance.

### T2 — rANS layer bit-exactness (no tolerance)

Decode `y_stream.bin` and `z_stream.bin` with the reference `indexes`
(embedded in the vector) and compare the decoded symbol arrays.

**Assertion:** `np.array_equal(decoded, reference_symbols)` — **exact**.

**Expected:** pass on any machine. 【实测 E1/E4】The rANS decoder is a pure
64-bit integer state machine (`rans64.h:118`, `rans64.h:126`); it has no
floating point and no thread dependence. Re-encoding the captured
`(symbols, indexes)` reproduces both byte streams exactly.

**Why this step exists:** it isolates the entropy layer from the network
layer. If T2 fails, the candidate's entropy coder is broken and **nothing
else in this document is meaningful**.

### T3 — Decoder's own index construction vs the reference index

Compute the conditional-CDF index tensors with the candidate's own
`build_indexes_conditional` (`base.py:95-100`) and compare against the
reference's.

**Assertion (pre-fix, informational):**
`n_mismatching_indexes` and `max |Δindex|`.

**Expected after fix P0-2 (scale snapping):** `n_mismatching_indexes == 0`.

**Expected before fix P0-2:** **> 0** and the count scales with the
candidate's float error. 【实测】At the *measured* cross-thread-count error
magnitude (1.53 × 10⁻⁵ absolute) **120 958 of 1 310 720** indexes flip per
1024×1024 frame; at 1 ULP, 15–25 flip.

> This step is the **primary conformance signal**. It is the earliest point in
> the pipeline where a cross-machine difference becomes visible, and it is
> *much* cheaper to check than the pixels.

### T4 — Desync detection on the latent symbols (no tolerance on the count)

Decode the full bitstream and compare the candidate's **decoded latent
symbols** against `symbols_ref.npy`.

**Assertion:**

```
n_diff = number of positions where symbols_candidate != symbols_ref
max_abs_delta = max |symbols_candidate - symbols_ref|

# HARD FAIL if the stream desynchronised:
assert n_diff <= N_SYMBOL_TOLERANCE       # see the table below
assert max_abs_delta <= 1
```

**Also assert the desync signature explicitly.** A desync is characterised by:

```
n_diff / n_total > 0.5      # measured: 0.939 for a single index flip
```

【实测 E8】A **single** flipped conditional-CDF index changes
**1 230 325 of 1 310 720** latent values (93.9 %) and **3 145 728 of
3 145 728** pixels (100 %), PSNR **4.98 dB**. A quantisation flip changes
**≈ 1** latent value.

**So the two are trivially separable**, and the latent-symbol count is the
right discriminator.

**Tolerances (proposed):**

| Quantity | Value | Basis |
|---|---|---|
| `N_SYMBOL_TOLERANCE` for a 1024×1024 frame | **≤ 64** latent symbols differ | 【实测】1 symbol at the measured thread-count error magnitude (1.53 × 10⁻⁵); 12 at 1 × 10⁻⁴. A factor-4 margin over the measured worst case. |
| scaling with area | `N = 64 × (W·H) / (1024·1024)` | 【推算】the flip count is proportional to the number of latent values, which is proportional to the pixel area |
| `max_abs_delta` | **≤ 1** | a quantisation flip is always ±1; a desync produces arbitrary deltas (measured max 1.46 × 10⁹) |
| desync flag | `n_diff / n_total > 0.5` ⇒ **hard fail** | 【实测 E8】0.939 for one index flip |

**Rationale for 64:** 【推算】at the measured error magnitude the expected
count is ≈ 1 symbol per 1024×1024 frame, and the 1 × 10⁻⁴ measurement gives
12. 64 leaves a 4–64× margin while remaining ~20 000× below the desync
signature. A tighter bound (say 8) would be defensible but would fail on
legitimately harder content; 64 is the recommended default and should be
re-tuned once a multi-frame corpus has been measured.

### T5 — Pixel-domain tolerance (a consequence, not a criterion)

Compare `pixels_candidate` against `pixels_ref.npy`.

**Assertion (recommended):**

```
max_abs_diff_8bit = max |pixels_candidate - pixels_ref| * 255   <= 32
psnr_db >= 35
```

【实测 E7】One latent symbol flip costs, at the worst sampled location,
**16.99/255** (middle channel, centre); typically **1–4/255**; over
≈ 23 000–69 000 pixels (0.7–2.2 % of the frame). A **desync** costs
**244/255** on 100 % of the pixels.

**Therefore:**
- `max_abs_diff_8bit ≤ 32` **passes** for a tolerable quantisation-flip
  count and **fails hard** for a desync (244 ≫ 32);
- `psnr_db ≥ 35` similarly separates the two regimes (desync measured at
  4.98 dB).

**Caveat, stated plainly:** a pixel tolerance alone is a **weak** test. It
cannot distinguish "10 symbols flipped" from "the stream desynchronised in a
region that happens to look similar". **T4 is the authoritative check; T5 is
a sanity check and a UX-facing metric.**

### T6 — Repeatability within the candidate machine (no tolerance)

Decode the same vector **5 times** in the same process and **5 times** in 5
fresh processes, at each of `torch.set_num_threads ∈ {1, 2, 4, 8}`.

**Assertion:**

```
# Within one thread count, in one process:
all 5 latent symbol arrays are identical
# Across thread counts:
all latent symbol arrays are identical      <-- REQUIRES the P0-2 fix
```

**Expected:** **pass** after P0-2 (index snapping) + P2 (canonical kernels).
**Expected before the fixes:** **fail**. 【实测 E5】On this machine, at
1 thread the second decode **crashed** with an access violation (0xC0000005)
inside `decompress_symbols` (`base.py:115`, called from `HPCM_Large.py:565`),
and the first decode's pixels differed from the 2/4/8-thread result.

> **This step is the one that catches the memory-safety bug.** A candidate
> that crashes here is non-conformant *and* unsafe.

### T7 — Memory safety (must not crash)

Run every decode under a subprocess with a bounded timeout.

**Assertion:** the decode process exits with code **0**, and does not raise
`0xC0000005` (Windows access violation) or any other fatal signal.

**Rationale:** 【实测 `_overread.py`】the rANS decoder keeps a raw
`uint32_t*` into the `std::string` heap buffer (`rans_interface.cpp:172-178`)
and reads one more word on every renormalisation (`rans64.h:136`) with **no
bounds check**. The encoder writes *exactly* the bytes the decoder consumes
(`rans64.h:96-103`), so there is **zero slack**. Any desync makes the
decoder walk off the end of the buffer. The exact integer model shows the
pointer reaching **1 word past the end** for a single flipped index.

**Until P0-1 is implemented, the candidate MUST pad every stream it decodes
with at least 2 sentinel words** so that the over-read is harmless rather than
fatal. The conformance runner should therefore run the decode in a subprocess
and treat a crash as a **hard fail with a distinct reason code**
(`"decoder-crash"`, not `"non-conformant"`), so that the two are not confused.

### T8 — End-to-end IPL6 round-trip

Decode `ipl6.bin` through the production path (`strong.reconstruct`) and
compare the rendered output with the reference render.

**Assertion:** the *reconstructed plane bytes* differ in ≤ 0.5 % of samples
and by ≤ 2 in 10-bit units.

**Rationale:** this exercises the container, the CRC, the codec and the
post-processing (resize + colour) together. The tolerances are looser than
T4/T5 because the pipeline includes a `lanczos` resize and a colour
conversion (`strong.py:45-51`, `strong.py:12-19`), both of which have their
own rounding.

---

## 6. Pass/fail summary

| Step | Check | Tolerance | Fails on |
|---|---|---|---|
| T0 | IPL6 CRC32 | exact | corruption |
| T1 | model / table hashes | exact | wrong artefact |
| T2 | rANS symbol decode | exact | broken entropy coder |
| T3 | conditional-CDF index | exact (post-fix) | float-derived index |
| T4 | latent symbol count | `≤ 64` per 1024×1024, `max Δ ≤ 1` | desync |
| T5 | pixel difference | `≤ 32/255`, PSNR ≥ 35 dB | desync (and a gross symptom of flips) |
| T6 | repeatability | exact, across thread counts | any nondeterminism |
| T7 | no crash | exit 0 | memory-safety bug |
| T8 | end-to-end render | ≤ 0.5 % of samples, ≤ 2/10-bit | integration |

**Overall verdict:** the candidate is **conformant** iff T0–T3 and T6–T8
pass exactly and T4–T5 pass within tolerance.

---

## 7. The reference conformance runner

The runner is `audit/conformance.py` (to be written). Contract:

```
python audit/conformance.py --vector <dir> --report <report.json>
```

It MUST:

1. run **every** decode step in a **subprocess** with a timeout, so that a
   crash is reported rather than taking the runner down;
2. record, per step: `status` (`pass` / `fail` / `error` / `crash`),
   the measured values, and the reason code;
3. write a machine-readable `report.json` and a human-readable summary;
4. never modify the vector.

### Reason codes

```
PASS
ARTIFACT_MISMATCH        # T1: wrong model / table
CRC_FAIL                 # T0: corruption
RANS_MISMATCH            # T2: the entropy coder itself is broken
INDEX_MISMATCH           # T3: the conditional-CDF index differs
DESYNC                   # T4: n_diff/n_total > 0.5
SYMBOL_TOLERANCE         # T4: too many differing symbols, but not a desync
PIXEL_TOLERANCE          # T5: pixel difference above tolerance
NONDETERMINISTIC         # T6: repeat decodes disagree
DECODER_CRASH            # T7: the decode process died
E2E_TOLERANCE            # T8: end-to-end difference above tolerance
```

`DESYNC` and `DECODER_CRASH` are the two that matter most, and they are
**not** the same: a desync that happens to land on a benign byte can produce
a corrupt-but-survivable decode, while a crash is a hard memory-safety
failure.

---

## 8. What the second machine must report back

A minimal, machine-readable report is enough:

```json
{
  "vector": "vec-1024-highentropy-01",
  "verdict": "CONFORMANT",
  "machine": {"cpu": "...", "torch": "...", "threads_tested": [1,2,4,8]},
  "steps": {
    "T0": {"status": "pass"},
    "T2": {"status": "pass"},
    "T3": {"status": "pass", "n_mismatching_indexes": 0},
    "T4": {"status": "pass", "n_diff": 0, "max_abs_delta": 0, "n_total": 1310720},
    "T5": {"status": "pass", "max_abs_diff_8bit": 0.0, "psnr_db": 999.0},
    "T6": {"status": "pass", "distinct_latent_hashes": 1},
    "T7": {"status": "pass", "exit_code": 0},
    "T8": {"status": "pass"}
  }
}
```

Anything other than `"verdict": "CONFORMANT"` must carry the reason code and
the measured numbers, so that the two sides can tell a **desync** (format
bug) from a **tolerance** (acceptable float difference) from a **crash**
(memory-safety bug).

---

## 9. Known limitations of this specification

1. **It does not make the decoder bit-exact.** It *measures* and *bounds* the
   difference. Bit-exactness requires the P0-2 and P2 fixes in
   `audit/CROSS-DEVICE.md` §Q5.
2. **The tolerances are derived from one machine and one image.** The
   rates should be content-independent, but the absolute counts will move
   with the corpus. **Re-tune `N_SYMBOL_TOLERANCE` after measuring a
   multi-frame corpus on at least two machines.**
3. **No GPU (D3D12 / CUDA) decode was measured.** The cross-device claim is
   an extrapolation from the *measured* CPU thread-count behaviour of the
   same class of operation. The project's own D3D12 FP32 GEMM already differs
   from a double-precision reference by `2.884e-06`
   (`IPL17-d3d12/work/gemm.json`), the same order as the CPU's measured
   thread-count error (1.25 × 10⁻⁶ … 1.5 × 10⁻⁵) — consistent with the
   claim, but not proof of it. **A D3D12 candidate must run the same vectors
   and report the same JSON.**
4. **T5's pixel tolerance is weak by construction** and is explicitly
   subordinate to T4.
5. The conformance vector contains the reference's *intermediate* outputs,
   which the production IPL6 format does not. This is intentional: it is a
   test artefact, and it is what makes failure mode **B** distinguishable
   from failure mode **C**.
