# InkPlane 图片编码器

在 Windows 上运行 `build\InkPlane.exe` 或 `build\ipl-image.exe`。使用独立程序目录时直接运行其中的同名文件。InkPlane 不内置 FFmpeg，图片读写通过外部进程完成。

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

一次文件夹任务共享设备状态。脚本若逐张启动程序，请先为本批新建一个空的临时目录，向每次编码传同一个 `-batch-state 目录`，裸帧命令使用 `--batch-state 目录`。结束后可删除该临时目录。

## 输入与输出

`-i` 接一张本地图片，最后一个参数是输出路径。输出以 `.ipl` 结尾时编码，否则按 IPL 解码。路径含空格时请加引号。默认拒绝覆盖，`-y` 允许替换目标，`-n` 明确禁止覆盖。

```powershell
.\build\ipl-image.exe -i "原图 01.jxl" -mode fusion -crf 36 -device auto a.ipl
.\build\ipl-image.exe -i a.ipl a.png
.\build\ipl-image.exe -i a.ipl a.jxl
```

- 输入通常由本机 FFmpeg 解出第一帧。常用 PNG、JXL、JPEG、WebP、AVIF、TIFF 和 BMP 可通过同一入口读取。动画只取第一帧，不自动旋转。
- 默认 RGB 无损按源精度保存 8、10 或 16 位。8 位图导出 PNG、JXL、TIFF 时保留 8 位。如透明度需要更高精度，整图用 16 位输出。10 位 RGB 以 10 位保存到 IPL，导出 PNG 时按全范围映射到 16 位，取高 10 位可还原原值。16 位源保持 16 位。
- JPEG 丢弃透明度，WebP 限 8 位且可能清除完全透明像素下的颜色，AVIF 输出 10 位。图形界面另存为完整分辨率的 PNG。
- 解码可读取新分量包 IPF1 和原有主要的 IPL 裸帧包。IPF1 需使用新版图片入口，旧的 `ipl.exe` 是独立无损工具。
- 处理 SDR 图像，不迁移 EXIF、ICC、HDR 元数据。默认 RGB 无损保留输入解码后的整数像素和透明度，原文件结构、元数据、调色板不随包保存。

## 选择模式

| `-mode` | `-preset`（首项为默认） | 用途 |
|---|---|---|
| `fusion` | `p1` | 默认。融合神经底图与传统恢复或残差 |
| `traditional` | `p1-gs`、`p2` | 偏向压缩率或偏向速度 |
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

`-preview` 只提取编码时写入的渐进预览。`-thumbnail` 可在完整解码时另写一张最长 1680×1080 的等比例 PNG，无需渐进码流。图形界面使用这张小图预览，另存时复制完整 PNG。出现错误时点“错误详情”可查看并复制完整信息。

## 设备

`-device auto` 依次尝试 `d3d12-linalg`、`vulkan`、`d3d12`、`d3d11`、`cpu`。批量编码在自动或指定 LinAlg 时遇到 LinAlg 失败，立即切换并在该批后续任务跳过 LinAlg。单张强制指定设备仍会报告失败。GUI 启动时检查本机 LinAlg 工作进程。`-devices` 报告检测结果和已知设备参数，实际任务还会检查首次计算是否成功。见 [LinAlg 便携版与驱动要求](LinAlg.zh.md)。

传统档的 GPU 前端分析图像活动度，变换和熵编码使用 CPU。L2/L3 仅支持 CPU。神经 CPU 路径使用 Windows WARP。N17L 解码需要匹配的 LinAlg 环境和权重，不能直接换用另一种熵模型。

D3D12 和 LinAlg 可直接编码 66×38、1922×1082 等宽高不能被 4 整除的图片。采样使用实际尺寸，4:2:0 和 4:2:2 的奇数边也可保留。GPU 内部补边不改变文件中记录的图像尺寸。
