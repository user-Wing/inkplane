# InkPlane · 静态图像编解码器

InkPlane 是面向动漫图片的帧内编解码研究项目。线条和台阶拟合与块预测、整数变换、上下文自适应算术编码和跨分量预测配合使用。编码端通过 D3D12 运行活动分析和精细线条拟合，解码使用 CPU。完整 IC3S 包包含解码所需的信息。P1、P2 为传统有损档。RGB 无损另有三档常规编码与逐图训练的神经编码。

项目目标是在 VMAF v1 等质下达到 AOM P4 的 0.70 倍体积，并利用 GPU 加速提高编码吞吐。画质评分统一采用源分辨率。20 张 4K 语料按 3840×2160 评分，在 VMAF 95 时，P1 和 P2 对冻结 AOM P4 的逐图等权几何体积比分别为 0.83808× 和 0.93413×。

- [4K 比较页](docs/4k-pareto.html)收录当前 P1/P2 和上一代 IPL、AOM AV1、SVT-AV1 原冻结图表。
- [历史实验与工具问题](docs/4k-tools.zh.md)收录逐图例外、边界护栏、SIMD、D3D12 和 SHA 校验。

## R4 图片工具

在 x64 开发者命令行执行 `build.cmd /mini`，用 `build\ipl.exe -p l1 input.png output.ipl` 归档，再用 `build\ipl.exe -d output.ipl restored.png` 解码。`mmax` 会搜索更多候选，耗时更高。分块归档支持显式选择设备。新生成的 ILS3 请用 R4 阅读，旧 ILS1/2 可继续读取。请保留原图的 ICC 等元数据。详见 [项目地图](project.md)。

## JPEG 像素无损

带 JPEG 支持的便携版可直接运行 `ipl.exe -p l1 原图.jpg 归档.ipl`，再用 `ipl.exe -d 归档.ipl 还原.png` 导出 RGB。l1 会利用分量间相关性快速编码。追求体积可用 `-p mmax`，它会额外尝试更复杂的模型，编码与解码都更耗时。两档均以 libjpeg-turbo 解出的 RGB8 为准，不保存原 JPG 文件、EXIF 或 ICC。请用同包新版解码器读取 l1 和 mmax 输出。新版也可解码此前的 JPEG 归档。详见[构建和像素约定](docs/lossless.zh.md#jpeg-重压缩)。

## RGB 与 RGBA 无损

用 `build.cmd /mini` 生成便携版。将 PNG、JXL 等静态图片拖到 `ipl.exe` 可生成同名 IPL，使用 `ipl.exe -d image.ipl` 还原 PNG。按源 RGB 位深保留 8、10 或 16 位，透明通道最高 16 位。详见[便携版使用说明](docs/ipl.zh.txt)、[LinAlg 安装](docs/LinAlg.zh.md)和[构建、单帧透明通道与神经接口](docs/lossless.zh.md)。

`l1` 优先压缩，`l2` 兼顾速度，`l3` 优先吞吐。极慢档 `mmax` 可用 GPU 逐图训练神经预测器。解码在 CPU 上进行，无需外部模型或编码时的显卡。

- 对 RGB16，`l1` 按残差分布选择 ILB1 或 ILB2。遇到大量重复色时，还会比较调色板包 ILP1。检测到特定的亮度和色度采样结构时，两档用 CPU 编写带完整 RGB 修正值的 ILG1。如果同时存在更小的调色板包，则选用 ILP1。
- 对至少 100 万像素的 RGB16，`mmax` 会保留常规档候选。调色板胜出时可跳过训练，其余图像比较含模型权重的 ILM1 与常规包，输出较小的一个。因此 `mmax` 输出也可能使用常规格式。
- 新解码器兼容原有 ILB1 和 ILM1。读取 ILB2、ILP1、ILG1 需要更新解码器。

先按下节构建。输入为交错 RGB，每通道一个小端 16 位整数。用 `--bits 10` 表示数值上限为 1023，默认尺寸 3840×2160。解码输出相同布局的裸像素。

```bat
python inkplane.py enc l1 input.rgb normal.ipl --bits 16
python inkplane.py enc mmax input.rgb max.ipl --bits 16
python inkplane.py enc mmax input.rgb vk.ipl --bits 16 --backend vulkan --adapter 610M
python inkplane.py dec max.ipl restored.rgb --workers 12
```

- `l1` 和 `mmax` 支持 `--backend linalg|d3d12|vulkan|d3d11`，可按设备名片段指定 `--adapter`。Windows 自动模式按可用性选择 D3D12 LinAlg、普通 D3D12、D3D11，无法使用 GPU 时保留 CPU 路径。LinAlg 加速线性拟合，神经训练使用通用计算着色器。`l2`、`l3` 仅用 CPU。
- GPU 拟合支持 8、10 和 16 位，范围从 1×1 到 3840×2160。便携版批量编码中 LinAlg 首次失败后优先使用 Vulkan。
- 构建 LinAlg 需在 `build.cmd` 运行前设置文件头所列的 `INK_AGILITY`、`INK_DXC` 和 `INK_HLSL`，并保留输出目录的 `agility` 子目录。未配置时可使用标准 D3D12 和 D3D11。
- Windows 或 Linux x64 安装 Vulkan SDK 和 glslc 后用 `python tools/build_vulkan.py` 构建独立无损程序。Linux 另需 C++20 编译器和 zlib 开发包。只有 Vulkan 版本时 `mmax`、`l1` 默认选择 Vulkan，常规 CPU 档仍可用。神经路径要求 CPU 支持 AVX2、FMA 和 F16C。

## Windows 构建与有损使用

使用 Windows x64、支持 AVX2 的 CPU、Visual Studio C++ x64 工具集及 Windows SDK 的 `fxc.exe`。P1/P2 编码需要 D3D12 设备。独立入口使用 Python 3.11 或更新版本。请在 x64 Native Tools Command Prompt 中运行：

```bat
build.cmd
build\verify.exe
python inkplane.py enc p1 input.yuv p1.ink --q 124
python inkplane.py enc p2 input.yuv p2.ink --q 122
python inkplane.py dec p2.ink decoded.yuv --workers 16
```

输入是一张裸栅格，平面顺序为 Y、U、V，格式为 BT.709 全范围居中色度 `yuv420p10le`。默认尺寸为 3840×2160，可用 `--width` 和 `--height` 指定。Q 的取值范围为 1–512，质量随内容而变。命令输出字节数、墙钟时间和 SHA-256。解码也可直接调用 `build\ink-d3d.exe dec 16 p2.ink decoded.yuv`。

- **P1** 使用单亮度块、联合色度预测、固定计数 CDF 重码及相位恢复。
- **P2** 在 4K 上每帧最多使用 16 个工作线程，采用 4×4 亮度和 3×3 色度分块、轻量搜索及紧凑 ICT2 色度包。UMA 设备可直接读上传缓冲。
- 当前解码器可读取本轮冻结的 P1、ICT1 及 ICT2。两档公开配方由 `inkplane.py` 应用。

较早的实验文档仍可查阅，[单平面 IPC1 规范](docs/SPEC.zh.md)记录历史内核语法。P1/P2 的当前配置与测量口径见上面的实验报告。

## 许可

项目采用 [GNU GPL v3](LICENSE)。仓库附带 [zlib 许可](zlib/LICENSE)，AVM 参考代码随附 [许可](src/AVM-LICENSE)与[专利条款](src/AVM-PATENTS)。

[项目地图](project.md)
