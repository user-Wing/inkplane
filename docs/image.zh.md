# InkPlane 图片编码器

## 传统 4K 档位

解码默认保留 R5 原精度。允许像素有细微变化时，可用 `ipl-image.exe -i input.ipl -r5-fp16 -f rawvideo output.yuv`。该开关仅影响带 R5 的图块，包括融合 i2 中的 R5 残差。实际启用时输出设备列表含 `fp16`。加速不可用时退回原精度，指定 `-device cpu` 优先。逐字节核对请保持默认精度，并固定设备和运行库。

预设 2 至 7 的 10 位 4:2:0 图像若由多个完整的 3840×2160 图块组成，解码全图时可自动重叠相邻图块的 CPU 和 GPU 工作。带透明通道、含不完整边块、只读预览或强制 CPU 时仍按原顺序逐块解码。

「传统有损」中，`preset2` 使用 Sift + R5，`preset3` 复核分块，`preset4` 使用 Fast + R5，`preset5` 与 `preset6` 分别是 S6 和 S8 渐变分流，`preset7` 为原版 S8 搜索。5 和 6 遇到动态范围大、强边缘少的画面时减少线条试算，改用渐变处理。细量化时跳过 R5。原 P2 的命令行名字仍为 `p2`。

命令行试验档 `-mode fusion -preset i1` 对完整 3840×2160、4:2:0、10 位图块比较整帧传统编码、R5 恢复、纯神经和融合结果。按画面特征选用区域、颜色、线条和模板工具，神经底图可附带局部亮度修正。请保留同版解码器。命令行以 P2 预设 2 为参照，检查颜色、线条和接缝等误差，无法保证指定的 VMAF。预览、边块和其他格式按 i2 处理。

建议使用 `-device auto`。指定 `d3d12-linalg` 时 P1 用普通 D3D12，指定 `vulkan` 时跳过 P1 并以预设 2 为参照。CPU 支持 P1，但多轮神经搜索很慢。全范围 YUV 裸帧需显式指定 `-colorspace yuv`。P1 的 R5 恢复使用原精度，`-r5-fp16` 不改变该路径。

解码请用同版程序，保留 `ipl-texture.exe`、`ipl-hyper.dll` 和 `neural` 目录。源码版请使用装有 ONNX Runtime 的图片构建环境，运行 `python -B tools/residual/entropy_build.py hundred` 和 `tools\build_hyper.cmd` 生成配套工具。缺少重排或局部恢复工具时编码跳过相关候选，已使用这些工具的文件仍需对应工具解码。

「融合」中的 `-mode fusion -preset i2` 将 N17 底图与预设 2 残差一起编码。完整的 3840×2160、4:2:0、10 位图块启用专用路径，预览和其他尺寸使用通用 P2 残差，其他采样和位深走分量编码。解码需保留便携包的 neural 和 image-runtime 目录。R5 可通过 DirectML 或 CPU 运行。

选择 `-mode traditional` 并指定 `-preset p1-ties`、`p2-mix` 或 `p2-pipe`。仅对 3840×2160 的完整 yuv420 10 位图块使用专用引擎，预览和不匹配的图块回到传统 P1 快速档或 P2。默认融合档和无损档保持原样。编码和解码须使用含这些工作程序的新版本。

在源码版图片命令行，`-mode traditional -preset p1-color` 对整块 4K 使用完整颜色场和渐变恢复。`-preset p1-pure` 使用 P1-Ties 的线条、色度和区域搜索。两档编码均建议 `-device d3d12`，可用 `d3d11` 或 `auto`。解码可用 CPU。输入全范围 YUV 时显式指定 `-colorspace yuv`，否则默认使用 IPT。非完整 UHD 420p10 图块回到 `p1-fast`。两档均不启动神经网络，旧版程序可能无法识别这两个预设名。

建议选 `-device auto`。P1-Ties 支持 D3D12、D3D11 和 CPU。P2 自动模式可用 D3D12 LinAlg、D3D12、Vulkan、D3D11 或 CPU，候选计算可叠加 CUDA。明确指定设备时不额外启用 CUDA。用全范围、居中色度的 YUV 做比较，IPT 可通过同一分量入口编码。各档借用传统 CRF 映射，切换格式或设备后请核对成像效果。仅使用可信来源的实验码流。


在 Windows 上运行 `build\InkPlane.exe` 或 `build\ipl-image.exe`。使用独立程序目录时直接运行其中的同名文件。InkPlane 不内置 FFmpeg，常规图片输入和部分融合码流仍需外部 FFmpeg。

## 设置 FFmpeg

启动时自动检查 `IPL_FFMPEG`、指定的 VS-Renderer-GUI 依赖目录、PATH 和常见安装目录。只检查候选位置，找到能运行的 `ffmpeg.exe` 和 `ffprobe.exe` 即停止。两个程序应放在同一目录，并保留所需动态库。

在“设置”页浏览或拖入 `ffmpeg.exe`，也可粘贴安装目录，点击“验证并保存”。手选路径优先，仅保存在本机。验证失败时仍使用原来的可用版本。重启时若路径失效，将尝试自动搜索。点击“自动搜索”找到可用版本后恢复自动模式。

独立 CLI 可用 `-find-ffmpeg` 检测，传入路径仅验证该位置。需要固定版本时在终端设置环境变量。

```powershell
.\build\ipl-image.exe -find-ffmpeg
.\build\ipl-image.exe -find-ffmpeg "D:\Tools\FFmpeg"
$env:IPL_FFMPEG = "D:\Tools\FFmpeg\ffmpeg.exe"
.\build\ipl-image.exe -devices
.\build\InkPlane.exe
```

## 文件夹批量编码

在“图像编码”页拖入文件夹或点击“选择文件夹”。所有子目录使用同一组编码参数，按文件逐张处理。常用的 PNG、JPEG、BMP、TIFF、WebP、AVIF、JXL、HEIF、GIF 等图片按扩展名筛选，格式可用性取决于外部 FFmpeg。动画只取第一帧。

默认将 `原图\第 1 话\封面.png` 写入 `原图_IPL\第 1 话\封面.ipl`。同一目录若还有 `封面.jpg`，两张图分别写为 `封面.png.ipl` 和 `封面.jpg.ipl`。输入和输出须为不同目录。扫描会跳过输出子目录和 Windows 目录联接。

已有文件直接跳过，坏图不阻断后续编码。点击“停止批量”会等当前图片处理完成。重新选择相同输入和输出即可继续。若要换参数重新编码，请另选空的输出目录。

命令行也可传入目录，例如 `ipl-image.exe -i "原图" -mode lossless -preset l1 "保存目录"`。可加 `-y` 替换同名输出。结束后报告编码、跳过、失败数量和实际设备，有失败时返回非零退出码。

图片命令行对传统 P1、P2 的 4:2:0 10 位目录任务复用 Direct3D 工作进程。自动或 D3D12 设备下，根据逻辑处理器数量，P1 最多同时处理两张，P2 最多三张。并行时需为每张在处理的图片预留临时磁盘空间。图形界面仍逐张调用，以便跟踪进度和停止。

一次文件夹任务共享设备状态。脚本若逐张启动程序，请先为本批新建一个空的临时目录，向每次编码传同一个 `-batch-state 目录`，裸帧命令使用 `--batch-state 目录`。结束后可删除该临时目录。

## 输入与输出

`-i` 接一张本地图片，最后一个参数是输出路径。输出以 `.ipl` 结尾时编码，否则按 IPL 解码。路径含空格时请加引号。默认拒绝覆盖，`-y` 允许替换目标，`-n` 明确禁止覆盖。

```powershell
.\build\ipl-image.exe -i "原图 01.jxl" -mode fusion -crf 36 -device auto a.ipl
.\build\ipl-image.exe -i a.ipl a.png
.\build\ipl-image.exe -i a.ipl a.jxl
```

- 原色无损 JPEG 在未请求渐进预览时优先使用随包的 ipl.exe。l1 和 mmax 仅保证 libjpeg-turbo 慢速整数逆变换和精细色度上采样输出的 RGB8 一致，丢弃原始元数据。启用分量转换或渐进预览仍走原图片流程。
- 输入通常由本机 FFmpeg 解出第一帧。常用 PNG、JXL、JPEG、WebP、AVIF、TIFF 和 BMP 可通过同一入口读取。动画只取第一帧，不自动旋转。
- 默认 RGB 无损按源精度保存 8、10 或 16 位。8 位图导出 PNG、JXL、TIFF 时保留 8 位。如透明度需要更高精度，整图用 16 位输出。10 位 RGB 以 10 位保存到 IPL，导出 PNG 时按全范围映射到 16 位，取高 10 位可还原原值。16 位源保持 16 位。
- JPEG 丢弃透明度，WebP 限 8 位且可能清除完全透明像素下的颜色，AVIF 输出 10 位。图形界面另存为完整分辨率的 PNG。
- 解码可读取新分量包 IPF1 和原有主要的 IPL 裸帧包。IPF1 需使用新版图片入口，旧的 `ipl.exe` 是独立无损工具。
- 处理 SDR 图像，不迁移 EXIF、ICC、HDR 元数据。默认 RGB 无损保留输入解码后的整数像素和透明度，原文件结构、元数据、调色板不随包保存。

## 选择模式

| `-mode` | `-preset`（首项为默认） | 用途 |
|---|---|---|
| `fusion` | `p1`、`i2`、`i1` | 默认 P1。i2 的完整 4K 图块使用预设 2 残差，i1 通过命令行启用整包选择 |
| `traditional` | `preset2` 至 `preset7`、`p1-color`、`p1-pure`、`p1-fast`、`p2`、`p1-gs`、`p2-tc` | 默认 P1，可用 `-mode traditional -preset p1`。P2 缩短搜索，保留 P1-GS 与 P2-TC 供压缩率对照 |
| `neural` | `n17` | 单独使用神经编码，需本机模型 |
| `lossless` | `l1`、`l2`、`l3`、`mmax` | 默认原样保留 RGB，也可选择分量无损 |

有损 `-crf` 为 1 至 63，默认 36。标定采用原生 3840×2160 动画、4:2:0 10 位和 VMAF v1。不同图片、采样和位深不保证同分。神经量化与 CRF 的步进不同，相邻两个数可能对应同一步长。融合 P1 在高质量区域会改变编码策略，用时和体积可能跳变。

## 采样、位深和色彩

4:2:0 遇到奇数宽或高时自动复制最右列或最下行补齐采样，解码只输出可见区域。比如 67×39 的图片仍输出 67×39，两个色度面各为 34×20。无需先缩放图片。

`-pix_fmt` 可选 `yuv444`、`yuv422`、`yuv420`、`yuv400`。`-depth` 可选 8、10、12、14、16。也可合并写成 `yuv422p14le`、`yuv444p`、`gray16le`。无位深后缀的 `yuv420` 默认 10 位，FFmpeg 的 `yuv420p` 表示 8 位。

`-colorspace ipt` 为默认值，使用 sRGB D65 与 [Ebner–Fairchild IPT](https://colour.readthedocs.io/en/develop/_modules/colour/models/ipt.html)，LMS 响应使用 0.43 次幂。I 取 0 到 1，P、T 以零为中心映射正负 1。`-colorspace yuv` 使用 BT.709 系数和全范围。两者均为居中采样。4:0:0 只存亮度或 I，解码输出中性灰。独立透明度为直通 16 位。

```powershell
.\build\ipl-image.exe -i illustration.png -mode neural -pix_fmt yuv444 -depth 16 -colorspace ipt n.ipl
.\build\ipl-image.exe -i page.png -preset p2 -pix_fmt gray12le -crf 30 g.ipl
.\build\ipl-image.exe -i sprite.png -mode lossless rgb.ipl
.\build\ipl-image.exe -i sprite.png -mode lossless -pix_fmt yuv422p14le -colorspace yuv planes.ipl
```

最后一条指令无损保留转换后的分量，采样和量化本身会改变 RGB。需要逐值还原原图时使用上一条指令。无损模式不接受 `-crf`。

## 裸分量与大图

```powershell
.\build\ipl-image.exe -f rawvideo -s 3840x2160 -pix_fmt yuv444p12le -colorspace yuv -i input.yuv -mode lossless planes.ipl
.\build\ipl-image.exe -i planes.ipl -f rawvideo restored.yuv
.\build\ipl-image.exe -i poster.png -progressive poster.ipl
.\build\ipl-image.exe -i poster.ipl -preview preview.png
.\build\ipl-image.exe -i poster.ipl -thumbnail thumb.png full.png
```

裸分量逐面存放 Y、U、V 或 I、P、T。灰度只有第一面。奇数尺寸的色度宽高向上取整。8 位各占一字节，其他位深使用小端 16 位无符号整数低位对齐。裸分量输出不附带透明度。编码器按原尺寸切块，单边上限 262144。

默认 RGB 无损用同目录的 `ipl-jxl.exe` 读取 JXL 的实际位深。其他模式在 FFprobe 无法给出有效尺寸或 JXL 超出整帧缓冲区限制时也会调用该工具。超大图请导出 PNG，程序按行分批写出像素。其他输入和输出格式仍受外部 FFmpeg 限制。请预留临时磁盘空间，光是输入栅格就需要宽 × 高 × 8 字节，另有分量数据和输出文件。

`-preview` 只提取编码时写入的渐进预览。`-thumbnail` 可在完整解码时另写一张不超过 1680×1080 的等比例预览，无需渐进码流。扩展名可选 `.png` 或无文件头的 `.rgba`（每通道 8 位）。图形界面直接加载后者，临时保留每像素 8 字节的完整图像。点击另存才按行写 PNG，无需再次解码。打开下一张图或正常退出时释放缓存。出现错误时点“错误详情”可查看并复制完整信息。

## 直接输出像素

```powershell
.\build\ipl-image.exe -i a.ipl -f rgba64le -thumbnail preview.rgba full.raw
.\build\ipl-image.exe -i a.ipl -f rawvideo planes.yuv
```

`rgba64le` 按行输出紧密排列的 R、G、B、A 四个小端 16 位分量，透明度未预乘，无透明度时 A 为 65535。JSON 的 `width`、`height` 是输出尺寸，`png_depth` 为另存 PNG 时应使用的位深，缩略图尺寸见 `thumbnail_width`、`thumbnail_height`。原生分量输出 `rawvideo` 的采样与色彩空间以码流为准。

将两种裸帧的输出路径写作 `-` 时，标准输出只发送一帧二进制数据，JSON 写入标准错误。通过二进制管道接收，避免终端文本转换。程序会先在临时目录完成整帧解码和校验。以下示例在 cmd.exe 中执行，尺寸需与输出一致。

```bat
build\ipl-image.exe -i a.ipl -f rgba64le - | ffmpeg -f rawvideo -pix_fmt rgba64le -s 3840x2160 -i pipe:0 -frames:v 1 a.png
```

## 设备

`-device auto` 依次尝试 `d3d12-linalg`、`vulkan`、`d3d12`、`d3d11`、`cpu`。批量编码在自动或指定 LinAlg 时遇到 LinAlg 失败，立即切换并在该批后续任务跳过 LinAlg。单张强制指定设备仍会报告失败。GUI 启动时检查本机 LinAlg 工作进程。`-devices` 报告检测结果和已知设备参数，实际任务还会检查首次计算是否成功。见 [LinAlg 便携版与驱动要求](LinAlg.zh.md)。

传统档的 GPU 前端分析图像活动度，变换和熵编码使用 CPU。L2/L3 仅支持 CPU。神经 CPU 路径使用 Windows WARP。N17L 解码需要匹配的 LinAlg 环境和权重，不能直接换用另一种熵模型。

N17 和融合 P1 在 Windows GPU 上按分块尺寸计算，独立 N17 还可折叠狭长图片。LinAlg 生成的 N17D、N17R 需要新版 LinAlg 解码器。若接收设备没有 LinAlg，可指定 Vulkan、普通 D3D12 或 D3D11 编码，三者共享 N17G、N17C 格式。新版仍可读取旧文件。

D3D12 和 LinAlg 可直接编码 66×38、1922×1082 等宽高不能被 4 整除的图片。采样使用实际尺寸，4:2:0 和 4:2:2 的奇数边也可保留。GPU 内部补边不改变文件中记录的图像尺寸。
