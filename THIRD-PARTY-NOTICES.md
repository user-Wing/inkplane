# Third-party notices

This repository contains code and derives from models published by third parties. Original InkPlane code is
under **GPL-3.0** (`LICENSE`). The third-party components and their licenses are listed below.

## 1. LIC-HPCM — "Learned Image Compression with Hierarchical Progressive Context Modeling" (ICCV 2025)

- **Owner / license:** `lyq133/LIC-HPCM` — **MIT License** (see
  `IPL15-baseline/official/LIC-HPCM/LICENSE`, reproduced verbatim in that folder).
- **Vendored here:** `IPL15-baseline/official/LIC-HPCM/` — the model definitions (`src/models/*.py`,
  `src/layers/*`), entropy-model wrapper (`src/entropy_models/*.py`) and the **rANS entropy-coder C++/Cython
  source** (`src/entropy_models/entropy_coders/unbounded_rans/{cpp_exts,third_party/ryg_rans}`).
- **Upstream reference:** repo fixed at commit `c271cfe2412071e7cacf4186825f1bbff4434664`. The
  `HPCM_Large.py` model definition corresponds to the pre-DataParallel revision
  `6d88b8a98f92683600ae695eb65504bd19324192` (with the one `device='cuda'` allocation literal changed to
  `device='cpu'` so it runs CPU-only — see `build_hpcm.py`).
- **Weights** (downloaded by `fetch_weights.py`; verified by SHA-256 there):
  - `hpcm-large-0.0035.pth` → `eb7308ab6e2de2b5d4e6b047b53fd49296289354e42bce0a9c5cbb2419994f67`
  - `hpcm-large-0.025.pth`  → `4607f7d8010490a42b5e320b8fbcceee6bacdf8f6b5ec422403ba670a7bb75c7`
  - `hpcm-large-0.0483.pth` → `ca6ebaf6cc607146ea88b53746ac6ca0fbc594907c6171d2c13a2403330701a9`
- **HPCM-Base weights** (downloaded by `IPL17-d3d12/tools/fetch_base_weights.py`; hashes recorded at fetch
  time into `IPL17-d3d12/weights/manifest.json`, per-Lambda).

## 2. FRAPPE — "Full input, Residual output Autoencoding with Projection Pursuit Encoder"

- **Owner / license:** `UT-SysML/FRAPPE`, distributed as the **`compressors`** PyPI package
  (`compressors==0.0.13`, see the wheel metadata `licenses/LICENSE`). Upstream repo fixed at commit
  `e693a580011d4ba5dc9a0e88f97762b87bdafc0e`.
- **Used as:** an *optional* alternative neural base in the candidate search (author's `compressors.frappe`
  model + `entropy_coding_hybrid`). Fetched on demand by `fetch_frappe_code.py` (wheel SHA-256
  `fd8113da7f0d303bc5c47bc463b4b64d28085b156c0dd4adf2ff27c997a80886`), **not vendored** in this repo.
- **Weights** (downloaded by `fetch_weights.py`; from `huggingface.co/danjacobellis/FRAPPE` @ `4a7b809e…`):
  - `frappe-18.safetensors` → `9521607d9bb7c66cfd4937066c8ae14889ee3454f28c2bbefaed5ae11b6b0bc2`
  - `frappe-21.safetensors` → `f11aba24c464cdf290320117da02ec7da6f97ccc6aaaadba02f0a056333ab79f`

## 3. ryg_rans

- **Owner / license:** Fabian "ryg" Giesen, public-domain/MIT-style — vendored inside
  `LIC-HPCM/src/entropy_models/entropy_coders/unbounded_rans/third_party/ryg_rans/` with its own `LICENSE`
  and `README`. Header-only (`rans64.h`, `rans_byte.h`, `rans_word_sse41.h`).

## 4. Vulkan headers & DXC

- `IPL17-d3d12/vulkan/include/vulkan/*` and `vk_video/*` are the **Khronos Vulkan-Headers** (Apache-2.0 / MIT,
  see `vulkan/include/vulkan/LICENSE.md`).
- The **DirectXShaderCompiler (DXC)** toolchain is required to build the Vulkan SPIR-V kernels but is
  **not** redistributed here; use the official DirectXShaderCompiler release (LLVM/MIT licensed).

## R5 推理运行库

便携版使用 ONNX Runtime DirectML 1.24.4。随包许可和第三方声明位于
`image-runtime/onnxruntime/LICENSE` 与 `image-runtime/onnxruntime/ThirdPartyNotices.txt`。

## 5. Reference / benchmark tooling (not redistributed)

- **AOM** (`libaom-av1`) for the `allintra` reference baseline, the **SVT-AV1** encoder for the SVT reference
  points, and **FFmpeg**/**libvmaf** (VMAF v1.0.16 model) for scoring. These are invoked as external tools
  and are not part of this repository; obtain them under their respective licenses.

---

*If you redistribute model weights downloaded by the fetch scripts, keep the upstream license texts and the
attribution above with them.*
