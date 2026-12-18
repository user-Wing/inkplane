# InkPlane · 非神经静态图像编解码器

InkPlane 是面向动漫图片的帧内编解码研究项目。线条和台阶拟合与块预测、整数变换、上下文自适应算术编码和跨分量预测配合使用。编码端通过 D3D12 运行活动分析和精细线条拟合，解码使用 CPU。完整 IC3S 包包含解码所需的信息。两档均使用传统编码工具。

当前优先解决在原分辨率 VMAF v1 等质下仍大于 AOM P4 的单图，并用 SSIMULACRA2 和目视检查复核细节。画质评分统一采用源分辨率。20 张 4K 语料按 3840×2160 评分，在 VMAF 95 时，P1 和 P2 对冻结 AOM P4 的逐图等权几何体积比分别为 0.83808× 和 0.93413×。

- [4K 比较页](docs/4k-pareto.html)收录当前 P1/P2 和上一代 IPL、AOM AV1、SVT-AV1 原冻结图表。
- [历史实验与工具问题](docs/4k-tools.zh.md)收录逐图例外、边界护栏、SIMD、D3D12 和 SHA 校验。

## 4K 动画压缩

可用 P1-Ties 保留线条和边缘，P2-Mix 兼顾体积和速度，P2-Pipe 侧重吞吐。使用 Windows x64、Python 3.11+、NumPy 和下文的 C++ 工具链。

~~~bat
call build.cmd
call uhd\build.cmd
python -m uhd enc p1-ties frame.yuv frame.ink --q 46
python -m uhd dec frame.ink decoded.yuv
~~~

输入为单帧 3840×2160 全范围、居中色度的 yuv420p10le。将档名换成 `p2-mix` 或 `p2-pipe` 可使用 P2。Q 范围 1 到 512，数值越小通常保留越多细节。请用新的输出名。裸包与通用图片容器分开读取。详见[项目地图](project.md)。

## 构建与使用

使用 Windows x64、支持 AVX2 的 CPU、Visual Studio C++ x64 工具集及 Windows SDK 的 `fxc.exe`。P1/P2 编码需要 D3D12 设备。独立入口使用 Python 3.11 或更新版本。请在 x64 Native Tools Command Prompt 中运行：

```bat
build.cmd
build\verify.exe
python inkplane.py enc p1 input.yuv p1.ink --q 124
python inkplane.py enc p2 input.yuv p2.ink --q 122
python inkplane.py enc p1-e3 input.yuv entropy.ink --q 67
python inkplane.py enc p1-c1 input.yuv trial.ink --q 67
python inkplane.py enc p1-c4 input.yuv reverse.ink --q 67
python inkplane.py enc p1-i3 input.yuv same-recon.ink --q 67
python inkplane.py enc p1-j5 input.yuv joint.ink --q 67
python inkplane.py enc p2-r input.yuv tiled.ink --q 62
python inkplane.py dec p2.ink decoded.yuv --workers 16
```

输入是一张裸栅格，平面顺序为 Y、U、V，格式为 BT.709 全范围居中色度 `yuv420p10le`。默认尺寸为 3840×2160，可用 `--width` 和 `--height` 指定。Q 的取值范围为 1–512，质量随内容而变。命令输出字节数、墙钟时间和 SHA-256。解码也可直接调用 `build\ink-d3d.exe dec 16 p2.ink decoded.yuv`。

- **P1** 使用单亮度块、联合色度预测、固定计数 CDF 重码及相位恢复。
- **P2** 在 4K 上每帧最多使用 16 个工作线程，采用 4×4 亮度和 3×3 色度分块、轻量搜索及紧凑 ICT2 色度包。UMA 设备可直接读上传缓冲。
- **P1-E3（实验）** 保持 P1 的解码像素，比较两种算术码流的完整长度，只在整包更小时采用新码流。请用本分支的解码器读取，旧版无法识别新增的熵编码语法。
- **P1-C1（实验）** 在 P1-E3 上用较低的梯度权重拟合恢复滤波。细线误差可能上升，尚未达到逐图体积目标。
- **P1-C4（实验）** 在 P1-C1 的大块量化阶段追加逆序系数搜索，编码更慢。保留线条优先时请先比较 P1-E3。
- **P1-H5 / P1-I3（实验）** 保持原 P1 解码像素，比较多种熵编码的完整包长。I3 加入按幅值排序的符号重码。
- **P1-F5 / P1-N5（实验）** F5 在逆序量化后做方向恢复。N5 保留公开量化，使用亮度引导的色度恢复。
- **P1-J5 / P1-Z5（实验）** 增加按幅值排序的符号重码和色度误差检查。Z5 在拟合时额外采样窄笔画及其两侧。部分图的色带或细线误差仍会升高。
- **P1-IT / P1-T5 / P1-TZ / P2-T / P2-TJ（实验）** 分别保持 P1、J5、Z5、P2-R、P2-J 的重建，利用局部轮廓预测残差符号，在候选整包中保留较小者。此路径增加编解码计算量，新包需用本分支解码。
- **P1-IU / P1-U5 / P2-U（实验）** 根据已解码的边缘模板与梯度排序多参考线方向，在 IT、T5、P2-T 基础上再比较一次实际包长，像素分别保持一致。
- **P1-M / P2-M（实验）** 复用上方和左侧块的频谱，用已解码亮度推断高光和同色区域的色度。与 P1-U5、P2-U 分别比较完整包长，保持相同像素。新增布局 187、188 需本分支解码。
- **P1-S / P2-S（实验）** 利用已解码 Y 和 U 的频谱细化色度系数概率。与 M 档逐包比较，像素不变。新增布局 191、192 需配套解码器。
- **P1-G（实验）** 检测噪声纹理与高光点簇，命中后在 P1-M 基础上另试区域码率分配。按完整包长和三平面重建误差决定是否采用，必要时回退到 P1-M。
- **P1-GS（实验）** 在 S 档复用区域搜索，收紧噪声触发范围，并对大面积高频背景调整码率代价。
- **P1-GC / P2-TC（实验）** 分别从 P1-GS、P2-S 的完整结果出发，按邻块和系数上下文重编码，压缩重复包头，保留较小包。相同量化参数下重建像素不变。使用 `enc p1-gc` 或 `enc p2-tc`，布局 61、62 及 ICR5 封装需要本分支解码器。
- **P1-GM（实验）** 在大面积缓变背景上试用共享控制点，逐块保留复杂轮廓。根据完整包长、三平面误差和梯度代价与 GC 竞争。使用 `enc p1-gm`，新增 ICR8、ICR9 封装。
- **P1-COLOR（实验）** 使用 `enc p1-color` 测试共享颜色场和渐变恢复，需使用同版解码器。暗场可能损失细纹，`--color-finish 0` 可关闭新增恢复。原有预设保持不变。
- **可选熵编码** 在 P1-COLOR 中加 `--color-entropy phase` 试用相位预测与概率混合。编码和解码会变慢，新格式需要配套解码器。
- **P1-AUTO（实验）** 用 `python inkplane.py enc p1-auto input.yuv output.ink --q 48` 从原图自动选择一套参数。输入为原生 10 位 YUV420，命令输出的 `policy` 记录实际路径。需配套解码器。
- **P1-GT（实验）** 在 GM 基础上用已解码的上侧和左侧模板联合重编码参考行、方向与同图复制向量。使用 `enc p1-gt`，只在整包缩小时启用新布局 53，重建与 GM 一致。请使用随本版本构建的解码器。
- **P2-A5 / P2-R / P2-J（实验）** 保持 P2 多区布局，单线程编码并使用与 F5 相同的亮度恢复。R 对多区 ICT2 追加重码，需要顺序解码亮度区。J 再按色边误差选择色度恢复。新熵语法及 ICR3 / ICR4 需使用本分支解码。
- 当前解码器可读取本轮冻结的 P1、ICT1 及 ICT2。两档公开配方由 `inkplane.py` 应用。

较早的实验文档仍可查阅，[单平面 IPC1 规范](docs/SPEC.zh.md)记录历史内核语法。P1/P2 的当前配置与测量口径见上面的实验报告。

## 许可

项目采用 [GNU GPL v3](LICENSE)。仓库附带 [zlib 许可](zlib/LICENSE)，AVM 参考代码随附 [许可](src/AVM-LICENSE)与[专利条款](src/AVM-PATENTS)。

[项目地图](project.md) · [传统工具来源与实测](docs/Tools-NEW/.md)
