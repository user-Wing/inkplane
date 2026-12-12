# Build instructions

Three independent things can be built: (A) the **native D3D12 compute tools**, (B) the **patched rANS decoder**
extension, (C) the **Vulkan backend**. The author's entropy extension (`unbounded_ans` / `_CXX`) is also built
here if you don't use a prebuilt wheel. All commands assume **a "x64 Native Tools Command Prompt for VS"** or
that `vcvars64.bat` has been sourced (the Python helpers discover VS/SDK themselves, but a clean env helps).

> Prerequisites (compiler, Windows SDK/`fxc`, Python 3.11, GPU) are in **`ENVIRONMENT.md`**. Model weights are
> downloaded separately — see `ENVIRONMENT.md` §3.

---

## A. Native D3D12 tools (`IPL17-d3d12`)

`tools/build_native.py` compiles the HLSL kernels with `fxc` (into `src/shaders/kernels.h`) and links the
benchmark/harness executables into `IPL17-d3d12/build/`.

```bat
cd IPL17-d3d12
python tools\build_native.py --target all
```

Targets produced (all link `d3d12.lib dxgi.lib dxguid.lib`, using `DelayLoad`):

| Exe | Purpose |
|---|---|
| `smoke_d3d12.exe` | 5-tap integer filter correctness vs CPU + micro-bench (`--json out.json --bench 5`) |
| `bench_gemm.exe` | FP32 GEMM throughput + numeric check (`--m 4096 --n 320 --k 5120 --reps 3`) |
| `bench_convt.exe`, `bench_convt_gemm.exe`, `debug_convt.exe` | transposed-convolution experiments (gather vs GEMM) |

`--target` accepts `smoke|gemm|convt|convtgemm|convtdbg|all`. Toolchain discovery: `vswhere` → `vcvars64.bat`
→ absolute `cl/link`; `fxc` from the newest `Windows Kits\10\bin\<ver>\x64`. **No generated `kernels.h` is
shipped** (it is produced by this step). Build outputs (`build/*.exe`, `build/obj/*.obj`, `shaders/kernels.h`)
are git-ignored.

Quick verification:
```bat
build\smoke_d3d12.exe --json work\smoke.json --bench 5
build\bench_gemm.exe  --json work\gemm.json --m 4096 --n 320 --k 5120 --reps 3
```

## B. Patched rANS decoder (`IPL17-d3d12/patch`)

The P0 patch turns an out-of-bounds read on stream desync into a **detected** error (`bytes_used`/`overran`).
It is built as a **separate** module `unbounded_ans_patched` so the upstream extension stays untouched.

```bat
cd IPL17-d3d12
python tools\build_rans_patch.py
```
Outputs `build/unbounded_ans_patched.pyd` (and a directory of intermediates). It needs `pybind11` + `numpy`
headers and MSVC. The script looks for a venv at `IPL15-baseline/official/.venv`; if your environment lives
elsewhere, either create that symlink/venv or edit the `VENV`/`PY` constants at the top of the script.
`tools/use_patched_rans.py` installs the patched decoder into the model modules at runtime.

## C. Author entropy extension (`unbounded_ans`, `_CXX`)

The upstream HPCM entropy coder ships as **source only** (no prebuilt `.pyd` in this repo). Build it into
`IPL15-baseline/official/LIC-HPCM/src/entropy_models/`:

```bat
cd IPL15-baseline\official\LIC-HPCM\src\entropy_models\entropy_coders\unbounded_rans
set CL=/std:c++17 /O2 /utf-8
python setup.py build_ext --build-lib ..\..
```
This produces `unbounded_ans.cp311-win_amd64.pyd` and `_CXX.cp311-win_amd64.pyd` next to `entropy_models.py`,
which is what `src/entropy_models/__init__.py` imports. Requires `pybind11` (in `requirements.txt`).

> On Windows the upstream `setup.py` uses `str(s) for s in ...` for source paths and can fail on absolute
> paths; the project's `build_hpcm.py` patches that to `str(s.relative_to(cwd))` before building. If your
> `setup.py build_ext` fails on paths, apply the same one-line change (see
> `IPL15-baseline/official/build_hpcm.py`). `build_hpcm.py` also fetches the pinned CPU model revision via
> `git show <rev>:src/models/HPCM_Large.py`; since **no `.git` is shipped inside `LIC-HPCM/`**, either run the
> direct `setup.py` build above (recommended; the shipped `HPCM_Large.py` is already the CPU-adapted revision)
> or add the upstream LIC-HPCM remote first.

## D. Vulkan backend (`IPL17-d3d12/vulkan`) — optional, parallel track

Builds SPIR-V compute kernels and a D3D12-vs-Vulkan bit-exactness harness. See
`IPL17-d3d12/vulkan/REPORT.zh.md` for the conformance results.

```bat
cd IPL17-d3d12\vulkan
python build\build.py
```

Requirements / notes:
- **DXC with SPIR-V codegen** is required. The Windows-SDK `dxc.exe` lacks SPIR-V output, so the project
  vendored the official DXC release under `vulkan/tools/dxc/` — **that toolchain is not shipped here**
  (~100 MB of binaries). Download the official DirectXShaderCompiler release and place its `dxc.exe` +
  DLLs at `vulkan/tools/dxc/bin/x64/` before building.
- Vulkan **headers** are shipped (`vulkan/include/`). You also need a Vulkan **loader/ICD** on the machine at
  runtime (the AMD driver provides the ICD).
- Output (`vulkan/build/spv/*.spv`, `build/obj/`, `build/*.exe`, `build/shared_kernels.h`, `build/_g_*.h`)
  is git-ignored; only `build/build.py` and `build/shader_manifest.json` are shipped.

## E. 原生 4K 编解码器（`IPL17-d3d12/native`）

Windows x64 需要 MSVC、Windows SDK 的 `fxc` 和支持 SPIR-V 的 DXC 1.8.2505.1。
把 `DXC` 设为该版本的 `dxc.exe` 完整路径。离线导出需要 Python 3.11+、PyTorch、NumPy、
SciPy、einops 和 §C 的两个扩展。按 [环境说明](ENVIRONMENT.md) 第 3 节单独下载
HPCM-Large λ=0.013 检查点，导出脚本会核对 SHA-256。运行编解码器无需 Python 或 CUDA。

```bat
cd IPL17-d3d12\native
python build.py
python export.py path\to\hpcm-large-0.013.pth
build\ipl17.exe encode input.rgb16 frame.n17
build\ipl17.exe decode frame.n17 restored.rgb16
```

输入为 3840×2160 交错 RGB48 小端原始文件（`.rgb16`）或 16 位 RGB PNG，解码输出为
`.rgb16`。使用新的输出文件名。保留 `build` 中的 `tables.bin` 和对应模型包。
`ipl17.exe` 优先使用 D3D12，缺少运行库或设备不可用时尝试 D3D11。也可直接调用
`ipl17-d12.exe`、`ipl17-d11.exe` 或 `ipl17-vk.exe`。默认编码 N17B（`teacher.pack`），
`encode-fast` 编码 N17F（`fast.pack`），解码按码流标识选择模型。

**可选的 D3D12 LinAlg 路径**需要支持 Shader Model 6.10 和矩阵指令的驱动与 GPU。
将 `IPL_LINALG_DXC` 设为 Microsoft.Direct3D.DXC 1.10.2611.19 的 x64 `dxc.exe` 完整路径，
`IPL_AGILITY_SDK` 设为 Microsoft.Direct3D.D3D12 1.621.0 解包根目录。运行
`python build.py linalg` 会生成 `build\linalg_codec.exe` 并复制 `D3D12\D3D12Core.dll`。
该程序只读写 N17L（`matrix.pack`）。跨设备交换优先用 N17B，N17L 的矩阵累加结果可能随驱动或设备变化。

---

## What is intentionally NOT in the repo

| Excluded | Why | How to get it |
|---|---|---|
| `*.pth`, `*.safetensors` model weights | multi-GB | `ENVIRONMENT.md` §3 (`fetch_weights.py`, `fetch_base_weights.py`) |
| `*.exe *.obj *.pyd *.dll *.lib *.spv *.ilk *.exp` | build outputs | build them (§A–D above) |
| `src/shaders/kernels.h`, vulkan `_g_*.h`, `shared_kernels.h` | generated by `fxc`/`dxc` | generated during build |
| `vulkan/tools/dxc/**` | ~100 MB vendored toolchain | download official DXC release |
| `work/`, `runs/`, `build/temp*` | experiment/run outputs | recreated at run time |
| reference corpus (`*.yuv/*.y4m/*.png`) | large media | your own 4K source (`ENVIRONMENT.md` §5) |

## Build/verify checklist (matches the original validation)

1. `python IPL17-d3d12/tools/build_native.py --target all` → no compile errors.
2. `smoke_d3d12.exe --bench 5` → filter mismatches = 0 (5-tap integer filter identical to CPU).
3. `bench_gemm.exe ...` → numeric max error ~1e-6, throughput reported.
4. Build entropy extension (§C) → `import src.entropy_models` succeeds; `unbounded_ans.load` round-trips.
5. `python IPL17-d3d12/tools/build_rans_patch.py` → `build/unbounded_ans_patched.pyd` imports.
6. (optional) Vulkan §D → `bench_crossdev.exe` reports D3D12 / Vulkan bit-exactness.
