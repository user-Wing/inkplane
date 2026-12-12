# InkPlane — Neural Intra Image Codec (research branch `IPL17-D3D12`)

> **This is a private research codec, not AV1 / AV2 / AVIF and not a subset or superset of any standard.**
> It is a **frame-intra (single still image)** learned image codec. The bitstream contains **only learned
> latents** (a `y` entropy stream and a `z` hyper-latent stream) — no pixels, no DCT coefficients. Decoding a
> picture therefore **requires running the synthesis network `g_s`**; the analysis network `g_a` plus a
> hierarchical-progressive context model produce and entropy-code the latents on the encode side.
>
> This repository is the **flagship "best-quality, neural" branch** of the internal *InkPlane-Lab* project:
> the D3D12-accelerated learned image codec with a cross-device-safe container (`IPL7`), a hardened rANS
> decoder (P0 patch), a Vulkan compute backend, and the full 4K rate-distortion study against AOM AV1.

---

## What this is / 这是什么

**English.** A learned image compressor that codes **native 4K still images** and, at matched perceptual
quality (VMAF v1.0.16), reaches a **geometric-mean 0.577× of AOM `libaom-av1` `allintra` cpu-used 4**
bitrate on a frozen 20-image 3840×2160 set (**18/20 images ≤ 0.70×**, range 0.456–0.856×). Encoding runs on a
consumer AMD Radeon 780M via **D3D12 general-purpose compute** (no NVENC/QSV/AMF fixed-function units);
decoding needs only CPU + PyTorch + the model weights + the `.ipl`/bitstream.

**中文。** 这是一个**原生 4K 静态图**学习式压缩器。在冻结的 20 张 3840×2160 图上，与 AOM `libaom-av1`
`allintra` `cpu-used 4` 在等 VMAF（v1.0.16）下相比，**比特几何平均 0.577×**（**18/20 张 ≤0.70×**，范围
0.456–0.856×）。编码在消费级 AMD Radeon 780M 上走 **D3D12 通用计算**（不使用 NVENC/QSV/AMF 等固定功能单元）；
解码只需 CPU + PyTorch + 模型权重 + 码流。完整结论见 [`IPL17-d3d12/REPORT.zh.md`](../IPL17-d3d12/REPORT.zh.md)。

> **Honest boundary.** 0.7× is met on 18/20 images; 2 images overshoot (one by 1.1%, one — a full-frame
> halftone dot screen — by 18.2%). Speed is **~22× slower than AOM p4** on the reference machine and a 10×
> target is proven unreachable on 780M (arithmetic lower bound); see `REPORT.zh.md` §7 / `TIERS.zh.md`.

---

## Repository layout / 目录结构

This tree preserves the **original multi-directory layout** the research scripts expect: the codec lives in
`IPL17-d3d12/` and its learned-model runtime + author model code live in the sibling `IPL15-baseline/official/`.
**Several tools assume you run them from the repository root** (they resolve `../IPL15-baseline/official`
relative to their own location, or use repo-root-relative paths — see `ENVIRONMENT.md`).

| Path | Contents |
|---|---|
| `IPL17-d3d12/` | The neural codec branch. `REPORT.zh.md` (headline RD study), `ROUND5/7/7-CONSISTENCY`, `DECODE.zh.md`, `TIERS.zh.md`, `RESOLUTION-AND-VOLUME.zh.md`; `tools/` (encode/decode/bench drivers), `prep/` (context-reduction & training-cost studies), `audit/` (cross-device conformance), `notes/` (av1gpu→HLSL analysis), `src/` (D3D12 helpers, HLSL kernels, benchmark harnesses), `patch/` (P0 rANS fix), `baseline/` (AOM p4 reference numbers), `vulkan/` (Vulkan compute backend + source) |
| `IPL15-baseline/official/` | Learned-model runtime and author-model code: `LIC-HPCM/` (HPCM-Large / HPCM-Base model definitions + C++/Cython rANS entropy coder **source**), `model_codec.py`, `bench_models.py`, `fetch_weights.py`, `build_hpcm.py`, `requirements.txt`, `REPORT.zh.md` |
| `LICENSE` | GNU GPL v3 (inherited from the InkPlane project) |

> The Vulkan `build/` directory keeps only `build.py` + `shader_manifest.json`; the vendored DXC
> toolchain (`vulkan/tools/dxc`) and generated SPIR-V/obj are **not** shipped — see `BUILD.md`.

**Not in this repository (intentionally):** model weights (`*.pth` / `*.safetensors`, multi-GB), compiled
binaries/objects (`*.exe *.obj *.pyd *.dll *.lib *.spv`), the FFmpeg/VMAF corpus, and all `work/` run outputs.
See `ENVIRONMENT.md` for how to obtain / build each of them.

---

## At a glance — the pipeline / 编码管线

1. **`g_a` (analysis, 12-layer conv + attention):** 3840×2160 RGB → **240×135×320** latent (1/16 spatial, 320 ch).
2. **Hierarchical-progressive context (super-prior `z` + 3-level, 10-step):** estimate per-coefficient distributions.
3. **Quantize + rANS:** ≈ **0.064 bit / latent sample** (most coefficients collapse to 0).
4. **`g_s` (synthesis):** latents → full 4K pixels. Decoder needs only this path.
5. **IPL7 container:** self-describing header, per-stream symbol **counts + shapes**, a **symbol CRC32**
   (exact desync detector) and a byte-sync check — so a non-conformant decoder **rejects** the file instead of
   emitting a corrupt frame. See `IPL17-d3d12/ROUND7.zh.md` and `audit/CROSS-DEVICE.md`.
6. **Optional CPU/GPU residual "line" fitting (`IPL` front-end):** on top of the neural base, sub-pixel
   step/band fits are searched and coded sparsely — the "InkPlane" hybrid, in `src/fine.hlsl` /
   `IPL15-baseline/official/model_codec.py` lineage.

## Key results (native 4K, 20/20 images) — 关键结果

| Metric | Value |
|---|---|
| Geometric-mean **neural / AOM-p4** bits @ matched VMAF | **0.577×** |
| Median | 0.557 |
| Range | 0.456 – 0.856 |
| Images ≤ 0.70× | **18 / 20** |
| VMAF range | 93.40 – 97.66 (mean 95.94) |
| Encode / decode (CPU, 8 threads) | ≈ 57.3 s / 57.9 s per 4K image |
| AOM p4 reference | 2.56 s / image |

Full per-image table, the halftone failure-mode analysis (`corr(8px-periodic energy, ratio)=+0.536`), the
half-res-vs-native 3.1 dB penalty, and the speed lower-bound proof are in
[`IPL17-d3d12/REPORT.zh.md`](../IPL17-d3d12/REPORT.zh.md).

---

## Start here / 从这里开始

1. **Read `ENVIRONMENT.md`** — host OS/compiler/GPU prerequisites, Python environment, and **how to obtain
   the model weights** (they are not in the repo) plus FFmpeg / VMAF model configuration.
2. **Read `BUILD.md`** — build the native D3D12 tools (`tools/build_native.py`), build the C++/Cython rANS
   entropy extension, and build/verify the Vulkan backend.
3. **Read `IPL17-d3d12/REPORT.zh.md`** for the RD study and `IPL17-d3d12/ROUND7.zh.md` /
   `IPL17-d3d12/audit/CROSS-DEVICE.md` for the container & conformance design.

## Provenance / 出处与许可

The learned models and their entropy coder are from **LIC-HPCM** (ICCV 2025, MIT-licensed, `lyq133/LIC-HPCM`)
and **FRAPPE** (UT-SysML, `compressors` library). The `LIC-HPCM/` subtree here is the unmodified upstream
model code (MIT); see [`THIRD-PARTY-NOTICES.md`](../THIRD-PARTY-NOTICES.md) for exact commits, licenses and
weight hashes. Original InkPlane code in this repository is released under **GPL-3.0** (see `LICENSE`).
