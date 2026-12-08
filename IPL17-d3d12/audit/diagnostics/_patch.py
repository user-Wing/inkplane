"""Patch CROSS-DEVICE.md: replace the 'honest alternative' + action list block."""
from pathlib import Path

p = Path(__file__).with_name("CROSS-DEVICE.md")
text = p.read_text(encoding="utf-8")

old_start = "But that only works **if the index failure mode is closed first**. So:"
old_end = "   genuinely negligible."

i = text.index(old_start)
j = text.index(old_end, i) + len(old_end)

new = """But this only holds **once the index failure mode is closed**. With the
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
   genuinely negligible."""

text = text[:i] + new + text[j:]

# also fix the "honest alternative" wording above
text = text.replace(
    """> **A cross-device decode may differ in a small number of latent symbols
> (expected ~1 per 1024x1024 frame at the measured thread-count error
> magnitude), producing a local pixel error of up to ~17/255 over ~0.7-2 %
> of the frame. The IPL6 CRC32 covers the bitstream and will always verify.
> A conformance test must therefore assert on the DECODED LATENT SYMBOLS, not
> on the pixels, and must separately assert that the rANS stream did not
> desynchronise.**""",
    """> **A cross-device decode may differ in a small number of latent symbols
> (measured: ~1 per 1024x1024 frame at the observed thread-count error
> magnitude), producing a local pixel error of up to ~17/255 over ~0.7-2 %
> of the frame. The IPL6 CRC32 covers the bitstream and will always verify.
> A conformance test must therefore assert on the DECODED LATENT SYMBOLS, not
> on the pixels, and must separately assert that the rANS stream did not
> desynchronise.**""")

p.write_text(text, encoding="utf-8")
print("patched")
