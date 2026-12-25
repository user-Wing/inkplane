# InkPlane · IPL 三分支合并版

在 Windows x64 上用 Slint 图形界面或命令行压缩静态图片，支持传统有损、神经有损、融合 P1 / i2 和无损。使用外部 FFmpeg 读写常见图片格式。

里程碑：传统-神经融合档 0.48X于AOM体积，一半速度；0.65X于AOM P4，2倍速。我们正在向0.35X，5倍速推进。

![InkPlane 图像编码页](docs/inkplane-gui.png)

想为 4K 图片多花编码时间换取更小文件，可以试用命令行 `-mode fusion -preset i1`。完整的 4K 10 位 4:2:0 图块会先处理纯色和渐变，再按画面内容尝试暗部简化、色度分块、跨块复制和神经底图补线。新融合包请保留同版解码器及配套模型，详见[图片使用说明](docs/image.zh.md)和[高纹理对照工具](tools/residual/README.md)。

当前图片流程不迁移 EXIF、ICC 或 HDR 元数据。需要保留拍摄资料、色彩配置或恢复原文件时，请保留原图。

## 选择 4K 档位

融合 `i1` 会对失焦画面保留渐变恢复，跳过线条拟合，同时检查原图中仍存在的细线。

在「传统有损」选择预设 2 至 7。优先体积可试 2 或 3，偏重速度可试 4 至 7。预设 5 和 6 会单独处理大范围平滑渐变。旧版 P2 仍可选。

打开带 R5 恢复的 4K 图片时，程序会自动尝试用 D3D12 和 DirectML 加速。请保留同版的 `ipl-r5.dll` 和运行库。首次打开需加载模型，在同一进程内连续解码可复用模型。

命令行解码可加 `-r5-fp16` 加快预览，10 位像素值可能变化。默认保留原精度。新版 4K 预设 2 可自动并行重建亮度和色度，保持原有像素值。完整的 8K 画面可交错解码多个 4K 图块，适用条件见[图片使用说明](docs/image.zh.md)。

在「融合」选择 i2 可以让神经网络编码底图，再由预设 2 补充细节。解码也需要运行两部分。无损归档可选 L1、L2、L3 或 MMAX。具体适用范围见[图片使用说明](docs/image.zh.md)。

在“图像编码”选择传统模式。P1-Ties 适合细线和色边，P2-Mix 偏向减小体积，P2-Pipe 偏向编码速度。对完整的 3840×2160、4:2:0、10 位图块启用，其他尺寸或格式沿用通用档。设备建议选自动。新档输出请使用同版解码器。

~~~powershell
.\build\ipl-image.exe -i input.png -mode traditional -preset p2-mix -pix_fmt yuv420 -depth 10 -colorspace yuv -crf 36 output.ipl
.\build\ipl-image.exe -i output.ipl restored.png
~~~

源码命令行可用 `-mode traditional -preset p1-color` 处理大片平涂和渐变，用 `p1-pure` 处理少色线稿。两档均可跳过神经网络，适用范围见[图片使用说明](docs/image.zh.md)。

另有三个 4K 档。`p2-fine` 偏向小体积，`p2-fast` 偏向吞吐，`p2-vote` 在支持的 NVIDIA 设备上用 CUDA 压缩系数符号，模块不可用时回退到 `p2-fast`。新档生成的 IPL 图片请使用同版程序解码。批处理裸帧和构建入口见[项目地图](project.md)。

## 开始使用

JPEG 归档可选无损模式并关闭分量转换。l1 优先速度，mmax 进一步压缩。两者保留 libjpeg-turbo 解出的 RGB8 像素，原 JPEG 文件与元数据不会写入归档。请使用同包解码器。

打开 `dist\<版本目录>\InkPlane.exe`，或将该目录内的 ZIP 完整解压后运行 `InkPlane.exe`，在“图像编码”页拖入图片或文件夹，选择模式和输出位置后开始编码。将 `.ipl` 拖入“解码预览”页即可直接查看像素，点击另存时再生成完整分辨率的 PNG。默认使用融合 P1、IPT、4:2:0、10 位和 CRF 36。首次构建请看[项目地图](project.md)。

**批量编码**　选择文件夹后自动包含子目录，默认在旁边创建以 `_IPL` 结尾的目录，保留层级并跳过已有文件。支持停止后从同一输出目录继续。命令行可用 `ipl-image.exe -i 原图 -mode lossless 保存目录`。4:2:0 自动补齐奇数边，解码恢复原始尺寸。

**设置**　启动时自动查找外部 FFmpeg 和 FFprobe。也可以在“设置”页选择 `ffmpeg.exe`，点击“验证并保存”。程序不内置 FFmpeg，无需修改系统 PATH。

**超大图片**　完整构建可读取超出 FFmpeg 单帧缓冲区限制的 JXL，按原尺寸编码并导出 PNG。界面单独生成缩略图，另存保留原始宽高。处理失败时可点击“错误详情”查看并复制完整信息。

```powershell
.\build\ipl-image.exe -i input.png -c:v ipl -mode fusion -crf 36 output.ipl
.\build\ipl-image.exe -i input.png -mode traditional -preset p1 -crf 36 drawing.ipl
.\build\ipl-image.exe -i input.jxl -mode traditional -preset p2 -pix_fmt yuv444p12le -colorspace yuv photo.ipl
.\build\ipl-image.exe -i input.png -mode lossless exact.ipl
.\build\ipl-image.exe -i output.ipl restored.png
.\build\ipl-image.exe -devices
```

- 有损 CRF 范围为 1–63，越小质量越高。36 以原生 4K 动画在 4:2:0 10 位下的 VMAF v1 中位数约 95 为目标，单张得分会波动。
- 传统模式下 P1 兼顾速度和体积，P2 缩短搜索时间。新路径用于 4:2:0 10 位，其他采样和位深继续按单平面编码。批量处理同一目录可复用 D3D12 设备。新紧凑码流需要配套解码器。
- 支持 4:4:4、4:2:2、4:2:0 和 4:0:0，以及 8、10、12、14、16 位。IPT 使用 Ebner–Fairchild 的 SDR 变换。无损默认原样保存解码后的 RGB 和透明度。“分量无损”只保证转换后的各分量逐值一致。
- 保留同目录的编解码器、模型和运行库。外部 FFmpeg 与 FFprobe 可通过 `IPL_FFMPEG` 指定。处理静态首帧，不迁移 EXIF、ICC 等元数据。

[图片命令行与兼容性](docs/image.zh.md) · [构建和依赖](project.md)

## 本地 R4 图片工具

在 x64 开发者命令行执行 `build.cmd /mini`，用 `build\ipl.exe -p l1 input.png output.ipl` 归档，再用 `build\ipl.exe -d output.ipl restored.png` 解码。`mmax` 会搜索更多候选，耗时更高。新生成的 ILS3 请用 R4 阅读，旧 ILS1/2 可继续读取。请保留原图的 ICC 等元数据。详见 [项目地图](project.md)。

## 原有裸帧接口

`inkplane.py` 仍使用原有的裸帧参数和量化步长。新图片封装请用 `ipl-image.exe` 或图形界面解码。

```powershell
python inkplane.py enc p1 input.rgb16 output.ipl --rgb --q 100
python inkplane.py dec output.ipl output.yuv
python inkplane.py enc l1 input.rgb16 lossless.ipl --bits 16 --alpha input.a16
python inkplane.py dec lossless.ipl restored.rgb16 --alpha restored.a16
```

默认 3840×2160。其他尺寸指定 `--width` 和 `--height`。RGB48LE 每像素依次存 R、G、B 三个小端 16 位整数。YUV420P10LE 使用 BT.709 全范围、居中色度，顺序为 Y、U、V 三平面。

| 档位 | 输入 → 输出 | 适用场景 |
|---|---|---|
| `p1` | 默认 YUV → YUV，加 `--rgb` 接收 RGB48LE | 新融合档，神经底图配合传统联合恢复。默认 q100 |
| `p1-gs` | YUV → YUV | 完整传统有损，保留区域分配、熵重码和联合恢复 |
| `p1-fast`、`p2` | YUV → YUV | 传统 P1 与较快的 P2，按区域并行编码 |
| `p1-classic`、`p2-tc` | YUV → YUV | 原 P1 与多轮熵模型择优的 P2，适合对照 |
| `n17` | RGB48LE → RGB48LE | 单独使用神经模型，默认 q100 |
| `l1`、`l2`、`l3`、`mmax` | RGB → 相同 RGB | 无损，裸帧指定 `--bits 8`、`--bits 10` 或 `--bits 16`，图片默认保留源精度 |

**选择质量**　传统档使用 `--q 1..512`。融合 P1 与 N17 的 `25..800` 表示神经量化步长百分比，100 保持原版步长。融合 P1 的 `1..24` 使用 q100 底图，再用 P1-GS 编码残差，耗时显著增加。两段的体积和质量不保证连续。Q 不等于 VMAF。

## 大图、预览和透明度

```powershell
python inkplane.py enc p1 image.rgb16 image.ipl --rgb --width 7680 --height 4320 --progressive --alpha mask.a16
python inkplane.py dec image.ipl preview.yuv --preview --alpha preview.a16
python inkplane.py dec image.ipl full.yuv --alpha full.a16
```

宽高各支持 1 至 262144。超出单块尺寸时自动分块。启用 `--progressive` 后先写预览，再写原尺寸分块。编码期间可对已写完预览的 `image.ipl.part` 执行 `dec --preview`，完成后发布为 `image.ipl`。返回的 `preview_bytes` 包含解码预览所需的完整前缀。预览用于浏览，质量验收请解码全图。

透明度为未预乘的 A16LE，每像素一个小端 16 位整数，独立无损。解码时省略 `--alpha` 会输出交错 RGBA64LE 或 YUV 后跟整幅 A16LE。单块已有颜色包可用 `alpha-pack`、`alpha-split` 原样封装和拆分。

## 设备与兼容性

- 编码省略 `--device` 时，依次尝试 `d3d12-linalg`、`vulkan`、`d3d12`、`d3d11`、`cpu`。批量编码中 LinAlg 首次失败即回退，后续图片沿用。单张强制指定设备时不可用会报错。兼容旧参数 `--backend linalg`。
- [LinAlg](docs/LinAlg.zh.md) 用于 N17L、无损线性拟合和传统 P1、P2 的大图方向筛选。L1、mmax 遇到适合网格或调色板的图像时可能直接在 CPU 上完成。L2、L3 只走 CPU。神经 CPU 使用 Windows WARP。
- N17 和融合 P1 在四种 Windows GPU 后端上按分块尺寸计算。新文件需要新版解码器。Vulkan、普通 D3D12、D3D11 共享动态格式，LinAlg 文件需要 LinAlg 解码。
- N17L 需要匹配的 LinAlg 环境和模型。旧 N17B 文件仍可读取。N17F 快速包可由兼容神经后端解码。新量化步长、渐进大图和融合包需要新版解码器。
- 仅需拖放 PNG、JPEG 或 JXL 做无损压缩时可用[独立便携版](docs/ipl.zh.txt)。便携版和 GUI 均支持单边 262144，大图按需分块。便携版需要整图内存。巨图建议用 GUI 或 `ipl-image.exe`。

## 分支更新

```powershell
python tools/integrate.py check
python tools/integrate.py check lossless
python tools/integrate.py merge --build
```

`check` 从 origin 获取更新，按顺序模拟合并，保留当前检出内容。要只更新一条分支，例如 `python tools/integrate.py merge neural-intra-codec-ipl17 --build`。实际合并要求当前位于干净的 `integration` 分支。

[项目地图](project.md) · [变更记录](CHANGELOG.md) · [传统历史实验](docs/4k-tools.zh.md) · [无损格式](docs/lossless.zh.md) · [神经研究分支](docs/neural-README.md)

代码采用 [GPL v3](LICENSE)。另见 [zlib](zlib/LICENSE)、[AVM 许可](src/AVM-LICENSE)、[AVM 专利条款](src/AVM-PATENTS)与[神经依赖声明](THIRD-PARTY-NOTICES.md)。
