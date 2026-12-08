# Environment & configuration

This file describes everything you must provide that is **not** in the repository (weights, FFmpeg, VMAF
model, reference corpus) and the exact host/runtime prerequisites. The **codec source, build scripts and
author model code are all included**; only the multi-GB weight files and external media tooling are omitted.

> Tested reference machine: **Windows 11 x64**, AMD Ryzen 7 7840HS (8C/16T, AVX-512), 31 GB RAM,
> **AMD Radeon 780M** (RDNA3, wave32, D3D12 + Vulkan 1.4 available, no CUDA), Python 3.11 x64,
> MSVC 14.51 (`C:\BuildTools\2026`), Windows SDK 10.0.26100. NVIDIA/CUDA paths are **not** used or calibrated.

---

## 1. Host prerequisites

| Requirement | Detail |
|---|---|
| OS | **Windows 10/11 x64** (the native D3D12 tools, `fxc`, `vswhere`, and MSVC toolchain are Windows-only) |
| Compiler | **Visual Studio 2022 / 2026 Build Tools** with the *Desktop C++ x64* workload (`cl.exe`, `link.exe`). `tools/build_native.py` discovers it via `vswhere`. |
| Shader compiler | **`fxc.exe`** from a **Windows SDK** (`cs_5_0` target). Discovered automatically from `C:\Program Files (x86)\Windows Kits\10\bin\<ver>\x64\fxc.exe`. |
| CPU | **AVX2** required for encoding; AVX-512 used opportunistically when present. |
| GPU | **Optional.** A D3D12-capable GPU enables the `speed 7/8` line-fit / analysis path; without it the CPU path (`speed 0..6`) still works. Decoding needs no GPU. |
| Python | **CPython 3.11 x64** (matches the `cp311` ABI of the author's prebuilt entropy extensions if you don't rebuild them; rebuilding from source also works). |

## 2. Python environment (model runtime)

Create and populate a virtualenv from `IPL15-baseline/official/requirements.txt`:

```bat
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r IPL15-baseline\official\requirements.txt
```

`requirements.txt` pins: `torch==2.7.1`, `torchvision==0.22.1`, `numpy==2.4.6`, `scipy==1.17.1`,
`einops==0.8.2`, `pybind11==3.1.0`, `safetensors==0.8.0`, `livecodec==0.0.1`, `timm==1.0.31`,
`imagecodecs==2026.3.6`, `zstandard==0.26.0`, `requests==2.34.2`. `pybind11` is needed to build the entropy
extensions; `imagecodecs` for the corpus I/O; `livecodec`/`timm` for model plumbing.

## 3. Model weights — NOT in the repo

Weights are multi-GB and are intentionally excluded. Two downloaders (with built-in SHA-256 verification)
are included:

### 3.1 HPCM-Large + FRAPPE  →  `IPL15-baseline/official/weights/`
```bat
python IPL15-baseline\official\fetch_weights.py
```
Fetches (from Google Drive / HuggingFace) and verifies:
- `hpcm-large-0.0035.pth`, `hpcm-large-0.025.pth`, `hpcm-large-0.0483.pth` (Lambdas of the ICCV-2025
  HPCM-Large model)
- `frappe-18.safetensors`, `frappe-21.safetensors` (FRAPPE-Image channel tiers)

The exact SHA-256 hashes are pinned in `fetch_weights.py` and listed in `THIRD-PARTY-NOTICES.md`.

### 3.2 HPCM-Base  →  `IPL17-d3d12/weights/`
```bat
python IPL17-d3d12\tools\fetch_base_weights.py
```
Fetches HPCM-Base checkpoints for `λ ∈ {0.0018, 0.0035, 0.0067, 0.013, 0.025}` and writes
`IPL17-d3d12/weights/manifest.json` (bytes + SHA-256). These are the **base** (8-block) checkpoints the
native 4K RD driver (`tools/native4k_rd.py`) loads.

### 3.3 FRAPPE author code (optional, only for the FRAPPE candidate path)
```bat
python IPL15-baseline\official\fetch_frappe_code.py   # extracts compressors/frappe/* into compressors-wheel/
```

> **Optional diagnostic/prep weights.** A handful of `IPL17-d3d12/prep/*` and `IPL17-d3d12/audit/*` analysis
> scripts reference an HPCM-Large `λ=0.013` checkpoint at `IPL16-p1/weights/hpcm-large-0.013.pth`. That
> directory is **not shipped** (it is an experimental tier). To run those optional analyses, fetch the
> `0.013` HPCM-Large checkpoint from the same LIC-HPCM release and place it at `IPL16-p1/weights/`. The core
> encode/decode/RD drivers do not need it.

## 4. FFmpeg + VMAF (for the quality sweeps, not for the codec itself)

The RD/benchmark drivers shell out to `ffmpeg.exe` (must have **libvmaf**) and a **VMAF v1.0.16** model.
The reference setup used:
- `FF  = C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe`
- `MODEL = ...\deps-full\vmaf\model\vmaf_v1.0.16\vmaf_v1.0.16_3d0h.json`

**You must edit the `FF` / `MODEL` constants** near the top of the tools that call ffmpeg (≈27 files, e.g.
`tools/native4k_rd.py`, `tools/baseline_aom.py`, `tools/stage_profile.py`, `tools/tiers.py`) to point at
**your** ffmpeg build and VMAF model. Everything is scored against the same 1080p viewport
(BT.709 full→limited) as documented in `IPL17-d3d12/REPORT.zh.md` §2.

## 5. Reference corpus (for reproducing the headline numbers)

The 20-image study used **3840×2160 16-bit RGB PNG** frames at `D:\Animation-Frame\Frames\20X-3840-2160`
(not shipped). Any true-4K source works if you keep the same colour pipeline the tools use: bicubic
`bt709/full`, `yuv420p10le`, center chroma. See `REPORT.zh.md` §2 for the exact `ffmpeg` filter string and the
frozen hashes.

## 6. Path conventions

- **Run scripts from the repository root** (or from `IPL17-d3d12/` for those that use `ROOT.parent`).
  The tools locate the model runtime as `../IPL15-baseline/official` relative to their own file, or via
  repo-root-relative paths — the private-lab absolute paths from the original workspace have been rewritten
  to be **repo-relative** so the tree is portable.
- There is **no `.git` inside `LIC-HPCM/`**; if you prefer to run `IPL15-baseline/official/build_hpcm.py`
  verbatim (it does `git show <rev>:src/models/HPCM_Large.py`), initialise/fetch the upstream LIC-HPCM repo
  there first. Otherwise build the entropy extension directly — see `BUILD.md` §3. The shipped
  `HPCM_Large.py` is **already** the CPU-adapted pinned revision, so no model edit is required to run on CPU.
