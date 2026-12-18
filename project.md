# InkPlane Lossless 项目地图

## 1. 发心

为动漫帧、插画和透明素材提供可逆归档。保留源图读入后的颜色位深、几何尺寸与独立透明度。
利用重复色、规则网格和可预测的通道关系缩小完整包。可耗时寻找模型，解码不依赖编码机器的 GPU 或外部权重。
验收以还原的可见像素、Alpha 及位深逐样本一致为准。重新输出的 PNG 不要求与源文件容器逐字节相同。

## 2. 快速开始

本机 Windows x64，从本分支目录启动 cmd。`Tests\build.cmd` 编译并运行原生自检。另用小图边界测试核对真实格式。

```bat
call Tests\env.cmd
call Tests\build.cmd
python tools\check_lossless_depth.py
python inkplane.py enc l1 input.rgb normal.ipl --bits 16
python inkplane.py dec normal.ipl restored.rgb --workers 12
fc /b input.rgb restored.rgb
```

示例使用 3840×2160、通道交错、每通道小端 16 位的裸 RGB。10 位也用 16 位容器，另给 `--bits 10`。图片文件走 `build.cmd /mini` 生成的 `build\ipl.exe`。核对三个常见问题：输入布局、位深声明、可选运行库是否随程序保留。

## 3. 架构决策

|选择|缘由与取舍|重估条件|
|---|---|---|
|调色板、网格和普通预测按整包竞争|颜色少不保证连同字典和索引仍小。限长回退约束最坏开销|小图包头或字典布局改变|
|JPEG 按解码 RGB8 归档|源量化系数可作预测，逐通道补差并校验。无需重建 JPEG 容器或保存元数据|更换参考解码器或预测算术时复核像素兼容性|
|模型可逐图训练，参数随包|共享模型会把解码绑定到外部版本。逐图训练计入全部模型字节|出现新可互解的参数语法|
|Alpha 单独保存|透明区域内的 RGB 也须保留，合成背景或预乘可能不可逆|明确引入其他像素语义|

## 4. 目录地图

下表省略同目录文件的 `src/` 前缀。

|环节|入口|
|---|---|
|裸帧、图片与原生分发|`inkplane.py`、`src/ipl_cli.cpp`、`src/ink_speed.cpp`、`lossless_dispatch.inc`|
|常规预测、残差和回退|`lossless.inc`、`lossless_blocks.inc`、`lossless_context.h`、`lossless_raster.inc`|
|重复色、特殊采样|`lossless_palette.inc`、`lossless_grid420.inc`，按实际颜色载荷竞争|
|JPEG 与大图|`src/jpeg_input.cpp` 读取参考 RGB8 与系数，`lossless_jpeg.inc` 处理 ILJ1 和 ILJ2 的共用预测、补差与校验，`lossless_jpeg_mix.inc` 实现 ILJ2 在线概率模型，`ipl_tiles.inc` 负责 IPG2 拼接。回归见 `tools/check_jpeg.py`。|
|设备与计算|`lossless_gpu.hpp`、`lossless_d3d12.inc`、`lossless_d3d11.inc`、`lossless_vulkan.cpp`、`lossless.hlsl`|
|测试、便携版|`tools/check_lossless_depth.py`、`tools/check_alpha.py`、`tools/package_lossless.py` 与本机 `Tests/`|

## 5. 入口与操作流

本分支没有完整图形界面。拖放图片到 `ipl.exe` 编码，`ipl.exe -d image.ipl` 还原 PNG。详见[便携版入口](docs/ipl.zh.txt)。集成版从图像编码页进入无损模式，再到解码预览页，界面代码在相邻的 InkPlane-Merge。

## 6. 外部依赖

|依赖|来源与接入|缺失时|
|---|---|---|
|Python 3.11+、MSVC x64、Windows SDK|本机 `Shared/env.cmd` 载入 VS 18、SDK 10.0.26100.0，运行 `build.cmd`|可使用已构建工具，无法重编|
|D3D12 LinAlg、D3D11/12、Vulkan|[安装说明](docs/LinAlg.zh.md)，Agility 1.621.0 与 DXC 1.10.2611.19 由 Shared 配置。Vulkan SDK 提供 glslc|无 LinAlg 可切普通后端。L2/L3 在 CPU 实现。无 Vulkan 时跳过该构建|
|libjpeg-turbo 3.1.2|[静态库构建](docs/lossless.zh.md#jpeg-重压缩)，便携版从 build/jpeg 或 JPEG_ROOT 下的 jpeg 链接|没有库时只保留 ILJ1、ILJ2 解码|
|libjxl 与 zlib|工作区 `Shared/JXL`、源码树 `zlib/`，按[构建说明](docs/lossless.zh.md)链接|JXL 相关便携功能单独检查，裸帧回归可独立进行|

## 7. 核心数据

`ILB1/ILB2` 为块编码，`ILP1` 使用调色板，`ILG1` 带完整 RGB 修正，`ILM1` 包含逐图模型。`mmax` 可能输出常规包，解码按标识分发。`ILA1` 只包一层，透明通道独立。旧读端不认识所有新格式，改动后同时测旧包、截断与错误长度。参考[无损格式](docs/lossless.zh.md)。

## 8. 代码拆解

当前 `src/ipc1.cpp` 约 2,852 行，`lossless_blocks.inc` 约 814 行，`lossless.inc` 约 641 行。大文件中先定位无损分发和格式边界，新增预测尽量与模型序列化和设备分配分开。改动 GPU 选择时保留 CPU 回读和最大包长检查。

## 9. 更新与发布

本地 `lossless` 对应 `github/lossless`。先验证普通档、GPU 档和边界位深。构建便携版后运行 `python tools/check_alpha.py`。集成树独立核验 Alpha 和分块。打包前核对 SDK 许可和运行库。结构、格式或回退策略改变时同步本地图，测试结果留在仓库外。

## 10. 当前状态

显式选择的后端通过 `ipl_cli.cpp` 传至 `ipl_tiles.inc`。自动分块保留 CPU 路径。`lossless_blocks.inc` 与 `mmax_walk.inc` 共享定点预测，低指令集走标量累加。

R4 统一入口为 src/ipl_cli.cpp。build.cmd /mini 生成 build/ipl.exe，未在图片入口全局启用 AVX2。decode_cpu.inc 按 CPU 和 XCR0 选档，IPL_SIMD 可设 auto、avx512、avx2、sse2 或 scalar。mmax_model.inc 保持 ILM1 的融合乘加和规约顺序，低档解码较慢，编码跳过需要 AVX2/FMA/F16C 的训练。

|改动位置|用途与限制|
|---|---|
|src/lossless_spatial.inc|ILS1/2 原条带顺序解码。ILS3 写入行边界和三个流的长度，G、R、B 以 16 行为同步单元。异常须唤醒等待者|
|src/decode_bias.inc|16 路上下文的整数更新，计数 254 与 255 对应相同移位。调整顺序须复测旧包|
|src/lossless_blocks.inc|ILB、调色板、空间预测候选比较和 16 位点积。隐藏色参与校验|
|src/decode_png.inc|并行 Sub 与 deflate 段合并。容器字节可变化，保留直通透明度|


便携版画布宽高各 1 至 262144，超过旧单包容量时写 IPG2。仍需整图内存，JPEG 自身尺寸和 WIC 内存流另有限制。JPEG 系数路径由 CPU 处理。l1 和 mmax 对适用尺寸使用整帧 ILJ2，l1 混合四组上下文，mmax 再试十六组并取较小包。读取系数行期间须保留 libjpeg 实例，逐行核对前等待参考 RGB 就绪。ILJ2 用定点运算同步编解码两端的概率更新，解码须按 Y、Cb、Cr 顺序处理。旧版五条带布局仍可解码。普通 RGB 的 L1 重压缩，L2 均衡，L3 重吞吐，mmax 可逐图训练。GPU 拟合受设备、尺寸和特性支持限制。小图、奇数末边、重复色临界及不可压缩数据均需覆盖。共用 `TestImages` 只读，构建物在 `build/` 和 `Tests/bin/`。测试以逐像素还原为先，有损 VMAF 排名不用于这里。

## 11. 故障排查

|症状|处理|
|---|---|
|尺寸一致但哈希不同|先核对读入位深、RGB 交错顺序、字节序、直通 Alpha，再比较解码样本|
|mmax 输出非神经包|检查候选完整大小和调色板提前退出，按包内标识解码|
|Alpha 测试找不到程序|先构建 /mini。普通 verify 与图片程序是两个入口|
|丢失 GPU 路径|确认驱动、agility 目录和后端参数，CPU 对照先用 L2/L3|
