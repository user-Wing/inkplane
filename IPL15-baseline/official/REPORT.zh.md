# HPCM-Large 与 FRAPPE-Image 独立实码流

## 模型和输入

HPCM 使用 ICCV 2025 原论文的 Large 网络及作者发布的 MSE 权重。三图均测最高两档 λ 0.025 和 0.0483。第一张图再测 λ 0.0035，以寻找门限的下端点。仓库固定于 `c271cfe2412071e7cacf4186825f1bbff4434664`。作者后来的 DataParallel 修改把十个原本固定为 1 的张量注册进状态字典，已发布的三个 checkpoint 均缺少这十个键。这里采用作者修改前 `6d88b8a98f92683600ae695eb65504bd19324192` 的 Large 模型定义，将其中一处 CUDA 张量初始分配改为 CPU。三个 checkpoint 都严格匹配该定义。Windows 本地用 MSVC 编译作者的 rANS、CDF 两个 C++ 扩展，构建脚本用相对源码路径生成目标文件。CDF 使用作者测试程序的 60 个刻度，输入按同一程序居中补零到 256 的倍数。[作者仓库及权重表](https://github.com/lyq133/LIC-HPCM/tree/c271cfe2412071e7cacf4186825f1bbff4434664) · [作者的 DataParallel 修改](https://github.com/lyq133/LIC-HPCM/commit/bfd3514be8e755e33d01ce40d6365d3e0a5e6c3c) · [原论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_Learned_Image_Compression_with_Hierarchical_Progressive_Context_Modeling_ICCV_2025_paper.pdf)

FRAPPE 使用原论文的 RGB 图像模型、作者发布的 `compressors==0.0.13` 及作者实现的 `entropy_coding_hybrid`。该熵编码器对小尺度使用 Zstandard、对大尺度使用 JPEG-LS。推理执行完整分析网络、整数量化、熵编码和完整合成网络。作者的 `config.json` 一共训练了 21 个通道档。18 和 21 通道各自有一套完整编解码参数。下载器从固定版本的 4,799,284,976 字节 safetensors 读取文件头和本档连续张量区间，重写本地文件头中的偏移，张量数据逐字节复制。原版 GitHub 的 `model.py`、`quantize.py` 和 `ops.py` 与此 wheel 中的文本一致。输入按原尺寸在右、下复制边界至 32 的倍数，解码后裁切回原图。[作者项目](https://github.com/UT-SysML/FRAPPE/tree/e693a580011d4ba5dc9a0e88f97762b87bdafc0e) · [作者发行包](https://pypi.org/project/compressors/0.0.13/) · [权重与配置](https://huggingface.co/danjacobellis/FRAPPE/tree/4a7b809ec413f1d35e3ffe1f3b8c6c9cd92bbd92/FRAPPE) · [原论文](https://arxiv.org/abs/2605.28992)

三张图均从现有 NEW-20 基准直接读取。输入原生为 BT.709 全范围居中采样的 10 位 4:2:0，来自同一 8 位母版的左移两位。两端以 FFmpeg bicubic、full range、BT.709 显式转换，在 RGB48LE 与归一化 float32 间交接网络。解码不接触源图，文件含识别码、模型档位、宽高以及全部熵流，预共享模型权重计入部署成本。体积为整个 `stream.bin` 的实际长度。每次独立启动编码进程和解码进程，原生亮度以 1023 为峰值计算 PSNR-Y，VMAF 与本仓库基准共用固定的 v1.0.16 3H 模型、冻结的参考视口以及 10 位 CAMBI 参数。每个样本的 `score.json` 均保留源图、码流、解码像素及参考视口哈希。[现有输入生成](../../IPC1-chroma/tools/new20_benchmark/bench.py) · [冻结的 10 位质量计算](../../IPC1-chroma/tools/nextgen_vmaf/native10/score.py) · [编解码适配](model_codec.py) · [测量入口](bench_models.py)

## 计时口径

CPU 为 AMD Ryzen 7 7840HS，8 核 16 线程。两个模型均使用 PyTorch 2.7.1+cpu 的 float32 推理，4 个算子内线程、1 个算子间线程，FFmpeg 输入输出转换均为 1 线程。原始两档测量期间，本机同时运行了其他率失真搜索。λ 0.0035 在原生独占测速结束后单独补测。下表是各档单次参考墙钟，不能据此比较其他编码器在独占机器上的速度。就绪用时包含文件读写、色彩转换、网络推理和熵编码或解码，排除解释器启动及模型加载。冷启动用时从父进程启动至子进程退出，包括导入、模型构建、加载与退出开销。`score.json` 的 `python_cpu_s` 是 Python 进程 CPU 时间，不包含 FFmpeg 子进程 CPU 时间。码流文件、10 位重建和逐点实测结果按模型、质量、图像 ID 保存在 [runs](runs/)。
HPCM-Large 的最高档在三张上均达到 VMAF 95，其中两张也达到 PSNR-Y 40 dB。FRAPPE 最高档在这三张的最高亮度 PSNR 为 36.00 dB，最高 VMAF 为 92.815。以下统计按图像逐张判断。只有某张图的相邻实测档夹住门限时，才按质量线性、文件大小对数线性插值。

| 模型 | 门限 | 有实测点达标 | 实测档夹住门限 | 区间内插值（图像 ID，字节） |
|---|---|---:|---:|---|
| HPCM-Large | PSNR-Y 40 dB | 2/3 | 2/3 | 147971622_p0，18,788 B、147973362_p0，33,617 B |
| HPCM-Large | VMAF 95 | 3/3 | 3/3 | 147971622_p0，16,207 B、147973362_p0，38,489 B、147977999_p0，143,604 B |
| FRAPPE | PSNR-Y 40 dB | 0/3 | 0/3 | — |
| FRAPPE | VMAF 95 | 0/3 | 0/3 | — |

| 模型及图像 ID | 门限 | 下端档位 / 实测质量 | 上端档位 / 实测质量 | 质量跨度 | 插值字节 |
|---|---|---:|---:|---:|---:|
| HPCM-Large 147971622_p0 | 40 dB | 0.0035 / 36.1292 | 0.025 / 42.4013 | 6.2721 dB | 18,788 |
| HPCM-Large 147973362_p0 | 40 dB | 0.025 / 39.6438 | 0.0483 / 41.6133 | 1.9696 dB | 33,617 |
| HPCM-Large 147971622_p0 | 95 分 | 0.0035 / 93.0842 | 0.025 / 97.2785 | 4.1943 分 | 16,207 |
| HPCM-Large 147973362_p0 | 95 分 | 0.025 / 93.9028 | 0.0483 / 95.7268 | 1.8240 分 | 38,489 |
| HPCM-Large 147977999_p0 | 95 分 | 0.025 / 94.9841 | 0.0483 / 96.2152 | 1.2311 分 | 143,604 |

| 模型 | 档位 | 图像 ID | 完整字节 | bpp | PSNR-Y (dB) | VMAF | 就绪编/解 (s) | 冷启编/解 (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| HPCM-Large | 0.0035 | 147971622_p0 | 10,641 | 0.0833 | 36.129 | 93.084 | 49.486 / 43.779 | 61.247 / 52.679 |
| HPCM-Large | 0.025 | 147971622_p0 | 26,733 | 0.2093 | 42.401 | 97.279 | 21.617 / 47.015 | 30.045 / 55.964 |
| HPCM-Large | 0.025 | 147973362_p0 | 31,717 | 0.3318 | 39.644 | 93.903 | 40.262 / 36.196 | 52.700 / 45.017 |
| HPCM-Large | 0.025 | 147977999_p0 | 142,981 | 0.5788 | 36.089 | 94.984 | 79.088 / 45.138 | 95.533 / 56.867 |
| HPCM-Large | 0.0483 | 147971622_p0 | 37,333 | 0.2923 | 44.469 | 98.181 | 24.301 / 25.693 | 33.316 / 35.520 |
| HPCM-Large | 0.0483 | 147973362_p0 | 43,753 | 0.4578 | 41.613 | 95.727 | 27.343 / 19.823 | 37.685 / 30.454 |
| HPCM-Large | 0.0483 | 147977999_p0 | 200,049 | 0.8098 | 37.887 | 96.215 | 33.118 / 33.361 | 40.434 / 40.725 |
| FRAPPE | 18 | 147971622_p0 | 36,309 | 0.2843 | 33.105 | 90.645 | 0.213 / 11.862 | 13.627 / 23.614 |
| FRAPPE | 18 | 147973362_p0 | 37,509 | 0.3924 | 33.021 | 80.545 | 0.179 / 10.933 | 12.387 / 24.186 |
| FRAPPE | 18 | 147977999_p0 | 120,077 | 0.4860 | 27.935 | 84.815 | 0.441 / 24.903 | 13.487 / 38.321 |
| FRAPPE | 21 | 147971622_p0 | 72,058 | 0.5642 | 35.774 | 92.815 | 0.196 / 13.085 | 13.691 / 24.914 |
| FRAPPE | 21 | 147973362_p0 | 77,857 | 0.8146 | 36.004 | 85.507 | 0.171 / 10.792 | 13.488 / 24.144 |
| FRAPPE | 21 | 147977999_p0 | 257,355 | 1.0417 | 31.385 | 89.220 | 0.361 / 24.575 | 13.643 / 38.177 |

## 权重 SHA-256

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| hpcm-large-0.0035.pth（第一张图的补测档） | 358948365 | `eb7308ab6e2de2b5d4e6b047b53fd49296289354e42bce0a9c5cbb2419994f67` |
| hpcm-large-0.025.pth | 358948365 | `4607f7d8010490a42b5e320b8fbcceee6bacdf8f6b5ec422403ba670a7bb75c7` |
| hpcm-large-0.0483.pth | 358948365 | `ca6ebaf6cc607146ea88b53746ac6ca0fbc594907c6171d2c13a2403330701a9` |
| frappe-18.safetensors，所用完整子模型 | 228964796 | `9521607d9bb7c66cfd4937066c8ae14889ee3454f28c2bbefaed5ae11b6b0bc2` |
| frappe-21.safetensors，所用完整子模型 | 230292480 | `f11aba24c464cdf290320117da02ec7da6f97ccc6aaaadba02f0a056333ab79f` |
| frappe-config.json | 462 | `f0b59a15b4a86813f670ea8a536f4c77a04373be9c4ea60ee79fe3b48a243f25` |

FRAPPE 完整聚合文件的 LFS SHA-256 为 `926180a6c7be2a70d6c982e44d5e6d9462ad93108962536a0379afdad0380fda`，取自作者托管的 LFS 元数据。表中两个子模型的哈希为本地重新封装后实算。HPCM 三档均按完整下载文件实算。PyPI wheel 的 SHA-256 为 `fd8113da7f0d303bc5c47bc463b4b64d28085b156c0dd4adf2ff27c997a80886`。[LFS 元数据](https://huggingface.co/api/models/danjacobellis/FRAPPE/tree/4a7b809ec413f1d35e3ffe1f3b8c6c9cd92bbd92/FRAPPE) · [Google Drive λ 0.0035](https://drive.google.com/file/d/15yDUVvEBn-7dMA9SBIQ2w28LJXBGntQo/view) · [Google Drive λ 0.025](https://drive.google.com/file/d/1oh8OwCLc8PEVMW1fc9LoC7G4385kHU5D/view) · [Google Drive λ 0.0483](https://drive.google.com/file/d/1VWLPQeDzBZgb1D2mZ9jLzLppXL8gUanH/view)

## 复现

以下 PowerShell 命令均在本目录运行。现有工作区已经安装所需组件，日常复跑直接执行第二段。全新环境需要 Python 3.11 x64、MSVC C++ 构建工具、Git 及仓库基准固定的 FFmpeg 和 VMAF 模型。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
git clone https://github.com/lyq133/LIC-HPCM.git LIC-HPCM
git -C LIC-HPCM switch --detach c271cfe2412071e7cacf4186825f1bbff4434664
& $py build_hpcm.py
& $py fetch_frappe_code.py
foreach ($q in @('0.0035','0.025','0.0483')) { & $py fetch_weights.py hpcm $q }
foreach ($q in @(18,21)) { & $py fetch_weights.py frappe $q }
```

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
foreach ($q in @('0.025','0.0483')) { & $py bench_models.py hpcm $q --threads 4 }
& $py bench_models.py hpcm 0.0035 --id 147971622_p0 --threads 4
foreach ($q in @(18,21)) { & $py bench_models.py frappe $q --threads 4 }
```

单张图可独立编码、解码。解码命令仅需要已安装的共享权重和码流，模型与档位由码流头选择。

```powershell
$src = '..\..\IPC1-chroma\results\new20-benchmark\input\147971622_p0\frame.yuv'
& $py model_codec.py encode $src sample.bin --model hpcm --quality 0.0483 --size 990 1032 --threads 4
& $py model_codec.py decode sample.bin sample.yuv --threads 4
& $py model_codec.py encode $src sample-frappe.bin --model frappe --quality 21 --size 990 1032 --threads 4
& $py model_codec.py decode sample-frappe.bin sample-frappe.yuv --threads 4
```
