# IPL 无损图片与单帧透明通道

[便携版使用说明](ipl.zh.txt)涵盖图片输入、拖放、解码、硬件限制和像素精度。便携版仅处理无损颜色包。完整工具还可组合传统有损或外部神经颜色包与无损透明度。

## Windows 构建

在 x64 Native Tools Command Prompt 中使用 MSVC C++17 和 Windows SDK 的 fxc。仓库自带 zlib。下载 [libjxl 0.13.0 静态 x64 SDK](https://github.com/libjxl/libjxl/releases/download/v0.13.0/jxl-x64-windows-static.zip)，将 %JXL_DIR% 指向解压后直接含 include、lib、licenses 的目录。

~~~bat
set "JXL_DIR=C:\SDK\x64-windows-static"
build.cmd /mini
build\ipl.exe --help
python tools\package_lossless.py
~~~

生成 build/ipl.exe 和 build/IPL-Lossless-Windows-x64.zip。编译时配置 VULKAN_SDK 会加入 Vulkan，需要 Python、glslc 和对应的开发库。Vulkan 运行库按需加载。可选的 D3D12 LinAlg 版需在编译和打包时设置下列变量，解压后保留 agility 子目录。

| 变量 | 目录或程序 |
|---|---|
| INK_AGILITY | Microsoft.Direct3D.D3D12 1.621.0 的 build/native 目录 |
| INK_DXC | 支持 cs_6_10 的 dxc.exe |
| INK_HLSL | 包含 dx/linalg.h 的着色器头文件根目录 |

完整工具另用 `build.cmd` 构建。可在两个版本都构建后运行 `build\verify.exe`、`python tools\check_lossless_depth.py` 和 `python tools\check_alpha.py`。它们分别检查本机内核、三种精度与调色板边界、四档透明图的像素 SHA-256 和损坏包拒绝。安装与驱动要求见 [LinAlg 便携版](LinAlg.zh.md)。

## JPEG 重压缩

在首次构建 /mini 前，用 Git、CMake、NASM 和 Ninja 准备静态 libjpeg-turbo。以下命令在仓库根目录执行。未提供该库时仍能解码 ILJ1 和 ILJ2，便携版不接受 JPEG 输入。

~~~bat
git clone --depth 1 -b 3.1.2 https://github.com/libjpeg-turbo/libjpeg-turbo.git build\jpeg-src
cmake -S build\jpeg-src -B build\jpeg -G Ninja -DWITH_SIMD=ON -DREQUIRE_SIMD=ON -DENABLE_SHARED=OFF -DWITH_CRT_DLL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build\jpeg --clean-first --target jpeg-static
call build.cmd /mini
python tools\check_jpeg.py
~~~

测试需要 Pillow。用 JPEG 参考解码的 RGB8 比较哈希。比较 JPEG 重压缩时直接执行 `cjxl input.jpg output.jxl -j 1 -e 5`，再用 `djxl output.jxl restored.jpg` 验证逐字节还原。另测纯像素压缩时，先将同一 RGB8 写作 PPM 再运行 `cjxl -d 0 -e 5`。这两个基线须分别报告。JPEGli 的系数转码需保留量化表和系数并复核 RGB8，常规 JPG Q100 不保证像素一致。

ILJ1 用同一扫描的量化表与系数预测 RGB，按条带编码非零数、位置、幅值和符号，再从相邻块边界预测直流分量。l1 联合相邻块与同块低频系数判断非零位置。mmax 逐条带比较该模型和原有三个候选。ILJ1 第 11 字节（从 0 起）低七位为档位，高位为 1 时每分量最多两条带，为 0 时沿用最多五条带。新版解码器仍读取旧包。

l1、mmax 对 262144 至 67108864 像素的受支持 JPEG 使用整帧 ILJ2。两档并行生成参考 RGB 与系数码流，逐行核对像素并补差。这个范围只限制额外候选，超出时保留原有单包或 IPG2 分块路径。l1 的档位字节为 `0x81`，采用四路概率混合，亮度至多 14 条带，两个色度分量各至多 8 条带，条带模型号为 3。mmax 比较 l1 与复杂模型的完整包大小。复杂模型每分量最多四条带，档位字节为 `0x94`，条带模型号为 4，兼容旧 `0x84` 双条带包。模型利用相邻块边界和同位置的已解码分量预测系数，混合 16 组统计量并逐位更新。解码每个分量时须先完成其参考分量。旧版本无法读取 ILJ2。

两种格式解码都用固定整数逆变换、色度插值和稀疏修正，最终校验 RGB8 的 CRC32C。JPEG 头、原熵码、元数据和外部模型均不参与解码。灰度、RGB 或不适合系数预测的采样使用普通 RGB 路径。

未使用 ILJ2 且超过 3840×2160 的系数预测图按 IPG2 切块，跨块插值差异随包修正。超过旧单包容量的普通图也可切块。便携版读取无预览的 RGB 或 RGBA 无损分块包，整图缓冲仍受内存限制。

## 裸帧接口

完整入口为 Python 3.11+ 的 inkplane.py。命令默认 3840×2160，其他分辨率编码或封装时同时指定 `--width` 和 `--height`。Alpha 输入为直通 A16LE，每像素一个小端无符号 16 位整数，无行填充。颜色输入保留透明区的 RGB，避免预先合成底色。

~~~bat
python inkplane.py enc l1 input.rgb frame.ipl --bits 16 --alpha input.a16
python inkplane.py enc mmax input.rgb neural.ipl --bits 16 --backend vulkan --adapter 4070 --alpha input.a16
python inkplane.py enc p1-classic input.yuv traditional.ipl --q 124 --alpha input.a16
python inkplane.py dec frame.ipl pixels.rgba
python inkplane.py dec traditional.ipl restored.yuv --alpha restored.a16
~~~

- l1、l2、l3、mmax 输入交错 RGB，每个样本占一个小端 uint16，数值低位对齐。用 `--bits 8`、`--bits 10` 或 `--bits 16` 声明范围，解码保持原数值。mmax 可逐图训练，权重随包存储。l1 和 mmax 的 GPU 后端可指定 linalg、d3d12、vulkan、d3d11。合并版也支持 `--device d3d12-linalg` 和 `--device cpu`。GPU 用于拟合与训练，硬件间可产生不同的包，按还原像素验收。
- p1-classic、p2 的颜色输入为 YUV420P10LE，颜色经过有损编码，Alpha 始终无损。
- 有 Alpha 时默认解码为交错 RGBA64LE 或 YUV420P10LE 后接整幅 A16LE。使用 `dec --alpha` 时向新文件单独写入 A16LE。无 Alpha 时保留既有颜色格式和输出布局。
- Windows 或 Linux x64 可运行 `python tools/build_vulkan.py` 构建独立的 ink-vk。Linux 还需要 C++20 编译器、zlib 开发包和 Vulkan SDK。该入口可编解码无损颜色包，也可封装、拆分下列有损颜色包。

## 神经有损 N17

合并版默认查找 `build/neural`。可用 `--n17-codec` 指定与 N17B 或 N17L 匹配的本地程序，保留它的模型、熵表和运行库。原生模型固定 3840×2160 RGB48LE，完整入口对其他尺寸自动分块、补边和裁边。外部工具遵循 `encode input.rgb16 color.n17` 与 `decode color.n17 output.rgb16`，模型文件不在本仓库的便携包中。

~~~bat
python inkplane.py enc n17 input.rgb16 image.ipl --n17-codec .\ipl17.exe --alpha input.a16
python inkplane.py dec image.ipl image.rgba --n17-codec .\ipl17.exe
python inkplane.py alpha-pack color.n17 wrapped.ipl --alpha input.a16
python inkplane.py alpha-split wrapped.ipl extracted.n17 --alpha extracted.a16
~~~

L1 和 mmax 的 GPU 拟合支持 1×1 至 3840×2160 的原始分块。宽高无需为 4 的倍数。GPU 上传时按分区处理末行末列，码流头和校验始终使用真实尺寸。早期补边的 IPG2 包仍可由合并版解码。

已有颜色包可用 alpha-pack 和 alpha-split 原样封装和拆分，无需加载模型。C 接口见 [image_front.h](../src/image_front.h) 的 `ink_alpha_pack`、`ink_alpha_split` 和 `ink_decode`。旧 `ink_rgb` 入口的 alpha 参数开启时会合成白底，保留透明度请传 0，再将与输出尺寸对应的 A16LE 附到颜色包。

## 无损颜色包

默认保留解码图像的 8、10 或 16 位精度。l1 和 mmax 对小图和边缘分块也尝试精确调色板，按颜色数预算提前退出，按含字典的完整长度择小。ILP1 的 8 位颜色表每通道用一个字节存储差值。16 位采样网格候选仍需满足其可逆条件。

所有档位的单个颜色包至多占 `14 + ceil(宽 × 高 × 3 × 位深 / 8)` 字节。外层分块目录、预览、Alpha 另计。新 8 位包和 ILR1 需使用新版解码器，原 10、16 位包仍可读取。

ILR1 的 14 字节头依次为魔数、宽高（各 2 字节）、源位深和标志（各 1 字节）、解码后低位对齐 RGB uint16 的 CRC-32C（4 字节）。多字节值采用小端。标志为 0 时依次按 RGB 和行序连续写入样本，低位在前，末尾补零。标志位 1 表示 16 位源的高低字节逐样本相等，只保存一个字节，还原时乘 257。标志位 0 仅用于单字节样本，按 R−G、G、B−G 变换，以左、上、左上做中值边缘预测并用 zlib 压缩模 256 的残差。

## 单帧格式 ILA1

所有多字节整数均为小端。无透明通道时直接输出颜色包。ILA1 只允许一层，颜色包为 ILB1、ILB2、ILM1、ILP1、ILG1、ILR1、ILL1、IC3S、IC3L、ICR1、ICR3、ICR4、ICR5、ICR8、ICR9、N17B、N17L、N17F、IPN1、IPJ1 或 IPJ2。旧解码器需升级后才能读取新封装。ILM1 携带神经预测参数，ILP1 保存精确调色板，ILG1 对采样网格记录完整 RGB 修正值。

| 字节偏移 | 长度 | 内容 |
|---|---:|---|
| 0 | 4 | ASCII ILA1 |
| 4、6 | 各 2 | 宽、高，必须与颜色包一致 |
| 8 | 1 | Alpha 存储位数，1、8 或 16 |
| 9 | 1 | 0 原始，1 zlib，2 常量 |
| 10 | 4 | 颜色包长度 C |
| 14 | C | 原始颜色包 |
| 14 + C | 至文件末尾前 4 字节 | Alpha 载荷 |
| 末尾 | 4 | 前面全部字节的 zlib CRC-32 |

常量模式固定为 16 位，载荷仅一个样本。其余模式按光栅顺序存储，模式 1 对以下字节序列做 zlib 压缩。

- 二值遮罩按低位在前连续打包，0 和 1 分别还原为 0 和 65535。行间不补齐，末字节未用位为 0。
- 所有样本可精确表示为 257 × v 时可用 8 位。每行从 0 开始，存储 v 与左邻之差模 256。
- 16 位样本每行从 0 开始，按模 65536 做水平差分，先写整幅低字节平面，再写整幅高字节平面。

解码器校验帧长度、CRC、尺寸、Alpha 解压长度和填充位。验收无损图片时按相同的像素布局计算 SHA-256，含 Alpha 的图同时核对全透明位置的颜色。传统有损和 N17 则对照无 Alpha 版本的重建颜色，并逐值核对源 Alpha。
