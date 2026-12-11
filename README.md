# InkPlane · 非神经静态图像编解码器

InkPlane 是面向动漫图片的帧内编解码研究项目。线条和台阶拟合与块预测、整数变换、上下文自适应算术编码和跨分量预测配合使用。编码端通过 D3D12 运行活动分析和精细线条拟合，解码使用 CPU。完整 IC3S 包包含解码所需的信息。两档均使用传统编码工具。

项目目标是在 VMAF v1 等质下达到 AOM P4 的 0.70 倍体积，并利用 GPU 加速提高编码吞吐。当前 P1 在冻结单线程锚的 VMAF 93–97 全带上实测为 0.71770×。P2 在本机 16 线程锚的 20 张共同观测区间为 0.79525×，近 VMAF 95 的整组冷启动为 44.48 秒，对照归档 AOM P4 为 53.20 秒。

- [4K 比较页](docs/4k-pareto.html)收录当前 P1/P2 和上一代 IPL、AOM AV1、SVT-AV1 原冻结图表。
- [实验结果与工具问题](docs/4k-tools.zh.md)收录逐图例外、边界护栏、SIMD、D3D12 和 SHA 校验。

## 构建与使用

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
