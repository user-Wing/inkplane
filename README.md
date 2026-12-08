# InkPlane — 非神经静态图像内编解码器（IC3S）

为动漫图片压缩而生的实验性编码方案。

我们旨在卸下一切包袱，用尽一切最好的工具，拿到最快的速度，最小的体积。
兼容性不是我们所考虑的问题。VS-Player可以播放，个人自构建ffmpeg可以转码，至于别的不如我们的软件让他们见鬼去吧！
最终目标：等VMAF V1 95时，0.7X于AOM p4，并利用GPU加速实现优于AOM的速度。
色彩空间支持YUV/IPT，杜比专有格式不考虑。
色深支持8/10/12/14/16/32bit，最大长宽262144。
采样支持444/422/420/400。

原生D3D11/12/Vulkan GPU加速，不走专用推理(如CUDA)。
为动漫调优，使用了zenrav1e的细分块技术，以及划时代的**线条拟合重建策略**，这是超越AOM的关键。
无损方面优于JPEG XL.

> **这不是 AV1 / AV2 / AVIF，也不是任何外部标准的子集或超集。** 它是私有研究格式：
> 一个只做**帧内（单帧静态图）**的彩色图像编解码器，解码只需要本仓库构建出的
> `ink-d3d.exe` 和 `.ic3s` 文件，不需要原图、分析图、模型权重或任何外部编解码库。
>
> **本分支不引入神经编码。** 全部算法为整数变换 + 上下文自适应算术编码，另含一个
> 固定的小整数「投影残差」工具（IPF1，见下）。没有任何神经网络、学习权重、
> ONNX/PyTorch/DirectML 推理；GPU 只用于 D3D11/D3D12 **通用计算**（精细线条拟合、
> 颜色转换与缩放），不使用 NVENC/QSV/AMF 等固定功能编码器。

本仓库是内部 *InkPlane-Lab* 研究工程中**非神经、压缩质量最好**的那一支
（彩色 IC3S 静态图编码器，P1/P2/P3 三档）。带神经基底的实验分支（HPCM/FRAPPE 等
学习式图像编码）**不在此仓库**，也不参与本仓库的编解码路径。

---

## 内容 / Repository layout

| 路径 | 内容 |
|---|---|
| `src/` | 编解码器 C++17 源码（单帧内核 `ipc1.cpp` + 平面调度 `ink_speed.cpp` + 编码端工具链 `*.inc` + HLSL 计算着色器 `*.hlsl` + `image_front.*` + `verify.cpp` 自检） |
| `zlib/` | zlib 源码（编译成静态库 `inkz.lib`；用于无损模式 ICL1 与 IPF1 压缩） |
| `build.cmd` | 顶层构建脚本（MSVC + fxc，产出 `build\ink-d3d.exe`、`build\verify.exe`） |
| `docs/` | 码流规范与实验文档（见下方索引） |
| `LICENSE` | GNU GPL v3 |

`docs/` 关键文档：
- `docs/SPEC.zh.md` — 单平面色度内核（IPC1）的完整码流规范、字段偏移、工具位、熵语法。
- `docs/PROTOCOL.zh.md` — 测量协议（AOM libaom P4 锚点、质量匹配、语料 SHA、计时口径）。
- `docs/STATUS.zh.md` / `docs/GAP.zh.md` — 已验证什么、还差什么。
- `docs/INTRA-TOOLS.zh.md` — SVT-AV2 风格帧内工具的映射与有亮度依赖的排除项。
- `docs/color-models.zh.md` — BT.709 U/V 与 ICtCp(BT.2020) PQ/HLG 分量处理。
- `docs/ARCHITECTURE.zh.md` / `docs/README-ipc1.zh.md` — 设计意图与内核使用说明。

---

## 环境 / Environment

- **操作系统**：Windows x64（Windows 10/11）。
- **编译器**：Visual Studio 2022 或 2026 Build Tools 的 C++ x64 工具集（`cl.exe`、`lib.exe`）。
- **着色器**：Windows SDK 的 `fxc.exe`（`cs_5_0`）。
- **zlib**：源码随仓库附于 `zlib/`（也可用环境变量 `ZLIB_DIR` 指向任意 zlib 源码检出）。
- **CPU**：编码需要 **AVX2**；`inverse_avx512.cpp` / `quant512.cpp` 以 AVX-512 编译，供支持的
  处理器使用（不支持时该目标仍可编译，运行路径按 CPU 特性选择）。解码不需要 GPU。
- **GPU（可选）**：编码端的精细线条拟合、颜色转换/缩放、活动分析走 **D3D11/D3D12 通用计算**；
  没有可用 GPU 时可走 `enc`（CPU 路径，`speed 0..6`）。程序以 `DelayLoad` 方式链接
  `d3d11.dll`/`d3d12.dll`/`dxgi.dll`，缺 GPU 也能启动（只是不能用 GPU 加速档）。

> 已在 AMD Ryzen 7 7840HS + Radeon 780M（AVX-512 可用、D3D12 可用）实机验证。
> 未在 NVIDIA/CUDA 路径标定（本实现不走 CUDA）。

### zlib 约定

构建脚本默认从 `.\zlib\` 读 zlib 源码（`zlib.h` 等）。若想用别处的 zlib 检出：

```bat
set ZLIB_DIR=D:\path\to\zlib
build.cmd
```

---

## 构建 / Build

在 **“x64 Native Tools Command Prompt for VS”** 中（或先 `call vcvars64.bat`），于仓库根目录：

```bat
build.cmd
```

脚本会依次：编译 zlib → 编译 `fxc` 着色器 → 编译 AVX2/AVX-512 内核 → 链接
`build\ink-d3d.exe` → 编译并运行 `build\verify.exe` 自检。

- 只构建主程序、跳过自检：`build.cmd /noverify`
- 产物：`build\ink-d3d.exe`（编码+解码）、`build\verify.exe`（自检）。
- 构建中间件（`*.obj`、`*_shader.h`、`inkz.lib`）与 `build/` 已被 `.gitignore` 忽略，不会提交。

手工等价命令（如需自行集成）见 `build.cmd` 内容；核心是：

```bat
cl /nologo /O2 /Ob3 /fp:precise /EHsc /std:c++17 /MT /utf-8 /I"%ZLIB_DIR%" /arch:AVX2 ^
   ink_speed.cpp inverse_avx512.obj quant512.obj activity.obj direct3d.obj ^
   /Fe:ink-d3d.exe /link d3d11.lib d3d12.lib dxgi.lib delayimp.lib ^
   /DELAYLOAD:d3d11.dll /DELAYLOAD:d3d12.dll /DELAYLOAD:dxgi.dll inkz.lib
```

---

## 用法 / Usage

输入为 **planar YUV 4:2:0、10-bit 小端**（Y 全平面、U 全平面、V 全平面，`yuv420p10le`，
chroma center）。`.ic3s` 是自包含码流，解码端只需 `ink-d3d.exe` + 该文件。

```bat
REM 编码（数值 Q，1..512；越小质量越高）  W H Q workers grid speed input.yuv out.ic3s recon.yuv
build\ink-d3d.exe enc 1920 1080 24 8 3 7 input.yuv out.ic3s recon.yuv

REM 解码  workers out.ic3s output.yuv
build\ink-d3d.exe dec 8 out.ic3s decoded.yuv
```

参数说明：

- `workers`：并行分片线程数（1..32），**不影响输出字节**（实测 1/2/4/8 线程产出的文件 SHA-256 相同）。
- `grid`：分片网格边长（1..4）。
- `speed`：CPU 0..6；7/8 走 D3D 精细线条分析（需 GPU）。`8` 强制 D3D，`7` 允许 CPU 回退。
- `Q`：整数量化步长（源样本单位，1..512）。解码仅凭码流即可恢复。

### 预设 / CRF 档位（P1 / P2 / P3）

编码端还提供与 SVT-AV1 对齐的 `crf0..63` 预设档。把「Q」位置换成 `crfNN`、把「speed」
位置换成 `p1|p2|p3` 即可（`crf0` 为无损 ICL1，保留原尺寸与 ICC）：

```bat
REM  W H crfNN workers grid p1|p2|p3 input out.ic3s recon.yuv
build\ink-d3d.exe enc 1920 1080 crf36 8 3 p3 input.yuv out.ic3s recon.yuv
build\ink-d3d.exe enc 1920 1080 crf0  8 3 p3 input.yuv lossless.ic3s recon.yuv
```

- **P1**：完整四叉划分搜索 + GPU 精拟合矩形候选 + 亮度中高频 AC 死区，体积最小。
- **P2**：精简 GPU 方块候选 + 8×8 早退，速度/体积折中。
- **P3**：原 D3D12 快档，最快。
- CRF 36 在开发基准上三档平均 VMAF v1 均约 95，见下节。

---

## 编码器概览（非神经）

1. **帧内分块预测 + 整数变换 + 上下文自适应算术编码**：8×8 / 矩形 / 四叉划分，
   方向/边界预测，DCT-II / DST-VII / 恒等变换，频率量化矩阵，可选后滤波；
   所有重建只依赖当前分量已重建的因果样本。
2. **线条/台阶几何工具**（可选工具位）：对边缘叶片做亚像素阶跃/窄带拟合，
   保留量化残差；只读当前分量，不读亮度或另一色度。
3. **GPU 通用计算（D3D11/D3D12）**：精细线条拟合与颜色转换/缩放。
4. **整帧容器 IC3S**：Y/U/V 各自独立可解码分区，字节与线程数无关。
5. **IPF1 固定整数「投影残差」工具（可选 `enc-frappe` 入口）**：一个固定的 4×4 全输入
   分析/加性合成滤波器组（**固定整数权重，非学习、非神经**），量化通道后加性重建，
   MED 预测 + zlib。仅作为独立的残差编码候选，不替换主路径。

码流中不含像素、也不含 DCT 系数以外的神经网络隐变量。解码端不需要任何权重文件。

---

## 自检 / Verification

```bat
build\verify.exe
```

自检覆盖：垂直系数与满 4×4 系数对独立 FP64 的 DCT 比对、48 个精细线条夹具（CPU 与
D3D11/D3D12 两路 GPU API）、AVX2/AVX-512 各 184,320 次量化比对、30 个活动分析夹具
（CPU/D3D11/D3D12）、8 个交错 RGB 拆分夹具。全部通过后退出码为 0。

端到端冒烟（任一 10-bit YUV420 帧）：

```bat
build\ink-d3d.exe enc 192 128 24 8 3 7 frame.yuv out.ic3s rec_enc.yuv
build\ink-d3d.exe dec 8 out.ic3s rec_dec.yuv
REM rec_dec.yuv 应与 rec_enc.yuv 逐字节相同
```

---

## 开发基准结果（供参考，来自开发语料 NEW-20Pic）

> 以下是作者在开发基准上的实测，**不是在本仓库重新跑出的通用承诺**；样本为二十张
> 1080p 插画，质量用 VMAF v1（1080p 视口）。详见 `docs/PROTOCOL.zh.md` 与 `docs/STATUS.zh.md`。

在固定 CRF 36（三档平均 VMAF v1 均落于 95 ±0.03）：

| 编码器 | 实测总字节 | 逐图等 VMAF 95 总字节 | 单路中位秒 |
|---|---:|---:|---:|
| InkPlane P1，CRF 36 | 1,353,969 | 1,288,041 | 8.277 |
| InkPlane P2，CRF 36 | 1,416,276 | 1,327,588 | 3.584 |
| InkPlane P3，CRF 36 | 1,447,096 | 1,387,940 | 2.712 |
| SVT-AV1 P2（lp=4） | 1,287,746 | 1,286,614 | 10.954 |
| AOM P4（8 线程） | 1,325,355 | 1,320,919 | 17.415 |

即在等 VMAF 95 下，P1 体积与 AOM P4 同量级（开发集上 P1 略小约 2.5%，P3 约 +5%），
编码吞吐 P2/P3 明显高于 AOM/SVT 软件 AV1；这是「非神经路径做到接近 AV1 体积」的定位。

---

## 诚实边界 / Honest boundaries

- **研究实现**：仅对可信、本地生成的输入测试；不是生产级、面向不可信码流的安全解码器，
  未做安全审计。遇到畸形码流会拒绝，但不等同于完整的攻击面加固。
- **私有格式**：与 AV1 / AV2 / AVIF / VVC 等标准**不兼容**，无标准互操作承诺。
- **单帧内**：只做帧内静态图；不做帧间/视频时域建模。
- **色域/位深**：主路径为 BT.709 全范围 10-bit 4:2:0 平面；另有 8/12/14/16 位与
  ICtCp(BT.2020) PQ/HLG 分量处理（见 `docs/color-models.zh.md`），不做 RGB/HDR 显示转换。
- **不含神经编码**：本仓库刻意排除一切学习式/神经编码路径与权重；若需要那类实验，
  属于另一个分支，不在本仓库范围。
- **GPU 仅通用计算**：不使用固定功能视频编码单元。

---

## 许可 / License

GNU General Public License v3.0，见 [LICENSE](LICENSE)。
依赖的 zlib 采用其自带许可（见 `zlib/LICENSE`）。
