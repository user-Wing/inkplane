# InkPlane 合并版项目地图

## 1. 发心与目标

让传统有损、RGB 无损和 IPL17 神经编码在同一工作区持续合并、构建和互操作。
用同一批原生 4K 图按等质量比较完整包长与耗时，保留三条路径单独验证的能力。
编解码器逐张处理静态图，界面负责编排文件夹任务。训练、视频、外部评分器和测试图集不进入代码仓。

## 2. 快速开始

JPEG 原色无损由 `ipl_image.py` 调用 `ipl.exe`。构建时 `JPEG_ROOT` 指向含 jpeg 和 jpeg-src 的目录，默认优先查找相邻 InkPlane-Lossless 的 build。缺少静态库时走原图片流程。系数与参考像素见 `src/jpeg_input.cpp`，ILJ1/ILJ2 见 `src/lossless_jpeg*.inc`。解码端由 `ipl_info.py` 识别包头，原生解码器检查像素校验和。

在 Windows x64 下运行 `build-all.cmd`，启动 `dist\<版本目录>\InkPlane.exe`。已配置机器会读取不入库的 `build/env.cmd`、`build/neural-env.cmd`。新机器依照第 6 节设置依赖后运行，首次导出模型可用 `python IPL17-d3d12/native/export.py hpcm-large-0.013.pth`。

- `python tools/check_progressive.py` 只测容器，无需设备。
- `python tools/check_devices.py` 使用模拟工作进程检查设备顺序、错误回退及码流匹配。
- `python tools/check_merge.py -v` 运行合并入口端到端自测，要求完整的 LinAlg 构建、模型和 FFmpeg。还会强制普通 D3D12 复核非 4 倍数尺寸。
- `build\image-env\Scripts\python.exe tools\check_image.py -v` 在 LinAlg 上检查四种模式、采样、位深、色度边界与 CRF 端点。
- `python tools/check_lossless_depth.py` 检查原位深、调色板临界尺寸和颜色包上限。`python tools/check_devices.py` 检查设备选择及批内回退。
- `build\image-env\Scripts\python.exe tools\check_large_png.py -v` 检查 PNG16 流式输出与整帧分配边界。图片测试中的 JXL 回退用例需要 `ipl-jxl.exe`。
- `python tools/check_ffmpeg.py -v` 检查自动搜索和显式路径。`cargo test --manifest-path gui/Cargo.toml --locked --release` 检查界面、递归扫描与同名输出。
- 遇到构建目录缺模型、裸帧布局错误或编译时 EXE 被占用，先查第 11 节。

### 原生 4K 编码

`gui/src/main.rs` 和 `main.slint` 的原有 4K 选项映射为 `p1-ties`、`p2-mix`、`p2-pipe`。`ipl_planes.py` 只把完整的 UHD 420p10 块交给 `uhd`，其余块分别使用 p1-fast 或 p2，预览、独立 Alpha 和 IPF1 长度及 CRC 仍由 `ipl_frame.py` 处理。解码按外层预设、块尺寸和采样格式分派。可用 `python -m uhd` 处理独立裸包。新档不改变旧档的解码规则。

`uhd/build.cmd` 将通用源码、共享文件和各自覆盖层放在两个独立构建目录。P1 使用 IMH3、可选色度修正及 IER1，P2-Mix 与 P2-Pipe 共用解码器，后者可写 IPE1。三个工作程序同图像入口一起分发。可选 `INK_NVCC` 指定 nvcc 构建 sm_89 模块。自动模式下 P2 的 CUDA 模块不可用时，候选生成回到 CPU，原始活动分析可继续使用图形设备。清理旧构建时一并移走不匹配的 cubin。

命令行另有 `p2-fine`、`p2-fast`、`p2-vote`。前者保留完整熵模型，后两者使用分级候选筛选与就绪色度队列。`uhd/__init__.py` 定义配方，`crf.py` 映射量化，`uhd/pipe/encode.inc` 管理调度。`p2-vote` 的 IPW2 由 `prefix_sign.inc` 和 `prefix_entropy.inc` 冷解，无 CUDA 时编码回退到 `p2-fast`。外层 IPF1 的档名字段为 8 字节，增加档位时须检查整帧读回。

传统界面增加 `preset2` 至 `preset7`，依次为 Sift、分块复核、Fast、S6 渐变分流、S8 渐变分流、S8。5、6 依亮度范围和强边缘比例识别平滑渐变。分块先验在构建时由 `uhd/pipe/prior.rc` 嵌入。Q > 8 且未命中周期纹理时使用 IPR5。运行时由 `build-image.cmd` 收入 `image-runtime`，源码解码安装 `onnxruntime-directml==1.24.4`。

`ipl_planes.py` 直接按分量读取 UHD 输出。`uhd/pipe/ink_speed.cpp` 按亮度覆盖范围调度独立 IPW2 色度任务。`uhd/r5.py` 在同一图片进程内复用 `dec-r5`，通过共享内存交换压缩包、原生帧和恢复系数。GUI 每次启动图片 CLI 时需重新初始化。

`ipl_frame.py` 对整块铺满的多块预设 2 至 7 图像按序预读一块。`uhd/r5.py` 分开保护原生进程和 GPU 队列，每个调用线程复用独立映射。连续输入可用两线程调用 `uhd.decode`，按提交顺序取结果。原生程序以 AVX2 为基线，反变换及符合位宽与边界条件的符号恢复可用 AVX-512，`INKPLANE_SIMD=avx2` 可强制回退。

`uhd.decode` 对 IPW2 模式 9 的非强制 CPU 请求，在至少 12 个逻辑处理器上默认使用 12 个工作线程，其他情况默认 4 个。显式传入 `workers` 优先。`dec-r5` 在可直接写回的 4K 分区帧上复用重建和去块缓冲。线程足够覆盖全部分区时，`ink_speed.cpp` 按 64 行发布未滤波像素，U 等到所需 Y 行及下方一行引导样本，V 等相应的 U 行。所有分区结束后才处理接缝和去块。其余布局沿用整块依赖。

`ipl_image.py` 的 `-r5-fp16` 经 `ipl_planes.py` 或 `fusion.py` 传给 `uhd.decode(..., r5_fp16=True)`。仅 R5 卷积和残差块使用半精度，输入特征和输出缩放保留 FP32。两种精度分开缓存。更新模型时同步核对 `uhd/r5.onnx`、`uhd/r5-fp16.onnx` 和 `uhd/r5.py` 的摘要，两个文件均由 `build-image.cmd` 收入运行库。

`uhd/pipe/r5.cpp` 在同一 D3D12 队列执行 `r5.hlsl`、三条带 DirectML 推理和末端滤波。显式关闭 IPF1 后处理的原生 IPW2 包可单用 D3D12 做整数恢复。缺少模块时原生包走 CPU，IPR5 走五条带与 `finish-r5`。指定 CPU 时跳过 GPU。核对像素时固定推理后端。

构建加速模块时，将 `INK_ORT_INCLUDE` 指向同版 ONNX Runtime 的 C/C++ 会话头文件和 `dml_provider_factory.h` 所在的同一目录。用包含 `DirectML.h` 与 `fxc` 的 Windows SDK 运行 `uhd/build.cmd`。`tools/stage_dist.py` 将生成的 `build/ipl-r5.dll` 与同版 `ipl-pipe.exe` 一并打包。

常驻裸帧批处理可执行 `python -m uhd.batch p2-vote jobs.csv`。需要 D3D12 LinAlg 构建。表头为 `input,q,output`，路径相对清单。`--lanes` 指定进程数，`--workers` 指定每个进程的图块线程数。

## 3. 关键决策

| 选择 | 原因及未选方案 | 重估条件 |
|---|---|---|
| Slint 界面调用独立图片 CLI | 预览传递 RGBA8 和 RGBA64LE 临时文件，跳过 PNG 往返。常规图像输入仍使用外部 FFmpeg | 需要注册 FFmpeg 内部编解码器时 |
| IPF1 保存原生分量布局 | 固定 420p10 的联合恢复器不能表达全部采样和位深。通用路径按实际平面尺寸及位深编码 | 统一原生多平面滤波器可用时 |
| 独立仓库和本地 integration 分支 | 保留三个上游提交为祖先，避免每次复制覆盖或污染原工作树 | 上游分支改名或重写历史 |
| IPG2 外层分块 | 原包尺寸字段多为 16 位，N17 的单次计算有尺寸上限。外层分块可保留旧包兼容性 | 单次可处理超大图且无需分块 |
| IPJ1 联合恢复、IPJ2 另存真实传统残差 | 单纯调小神经量化步长会遇到质量上限。恢复参数只有 468 字节，高质量时才付出完整传统编码开销 | 更换模型、步长或恢复器 |
| 录入实际神经码流类型 | N17L 与 N17B 的熵上下文不通用，禁止解码时按设备强行跨格式 | 新后端确认可逐符号互解 |
| 传统 P1 快速档与 P2 分区独立搜索 | 原生 420p10 用亮度 4×4、色度 3×3 上限。GPU 做源图筛选，CPU 用重建邻域判断实际码长。跨区继承熵状态会串行化亮度解码，仅在 P2-TC 等重码配方启用 | 有独立可解码的概率初始化方案时 |

## 4. 目录地图

本机工作区的三个开发入口分别见[传统熵编码](../InkPlane-Traditional/project.md)、[无损 RGB](../InkPlane-Lossless/project.md)和[神经静帧](../InkPlane-Neural/project.md)。各分支先独立验证，再到本目录核对容器、界面与旧包兼容。传统实验资料迁至 `../Lab/Native4K/`，不放入分发包。

| 位置 | 职责 |
|---|---|
| `gui/src/main.slint`、`gui/src/main.rs` | 三页布局、拖放、后台编解码、批量进度与停止、预览和文件选择 |
| `gui/src/batch.rs`、`gui/src/settings.rs` | 子目录枚举与同名处理、外部程序验证与路径偏好 |
| `gui/src/frame.rs` | 校验 CLI 返回的像素尺寸，持有私有全图缓存，另存时按行写 PNG 并替换目标 |
| `ffmpeg_path.py` | 枚举本地安装目录，验证 FFmpeg 与 FFprobe，按需为图片 CLI 提供路径 |
| `ipl_image.py`、`image_io.py`、`ipl_info.py` | 图片 CLI、外部 FFmpeg 进程、旧包探测 |
| `src/ipl_jxl.cpp`、`large_png.py` | 绕过整帧大小限制，分别提供 libjxl 映射输入、PNG16 按行输出 |
| `ipl_color.py`、`crf.py` | D65 IPT 与 BT.709 变换、居中采样、预设量化步长 |
| `ipl_frame.py`、`ipl_planes.py`、`src/ipl_plane.cpp` | IPF1 容器与大图、分量编解码、IPC1 原生位深和设备调度 |
| `inkplane.py` | 裸帧命令、设备调度、传统配方、透明度和多块读写 |
| `fusion.py` | IPL17 常驻会话、色彩转换、补边裁切、联合层封装 |
| `progressive.py` | 大图按行寻址、预览和逐块 CRC |
| `src/ink_speed.cpp`、`src/encode.inc`、`src/ipc1.cpp` | 原生命令、传统有损与熵编解码 |
| `src/patch_filter.inc`、`src/frame_alpha.inc` | 联合恢复滤波、单块透明封装 |
| `src/lossless*.inc`、`src/mmax*.inc` | 常规与神经无损 |
| `src/direct3d.cpp`、`src/lossless_vulkan.cpp` | 传统分析和无损设备实现 |
| `src/intra_matrix.hlsl`、`src/next_predict.inc` | LinAlg 批量计算方向残差的 Walsh–Hadamard 变换，复用活动图高位返回两个方向。其他设备由 CPU 排序 |
| `src/compact_header.inc`、`src/recode_coeffs.inc`、`src/patch_filter.inc` | 紧凑帧头、熵模型重码和分区拟合。尺寸探测用 `compact-info`，完整解码验证 CRC |
| `IPL17-d3d12/native/` | 神经工作进程、着色器、模型导出工具 |
| `IPL15-baseline/official/` | 模型定义、熵编码源及研究工具 |
| `tools/`、`docs/`、`zlib/` | 构建和合并检查、协议与历史报告、压缩依赖 |

## 5. 入口与操作流

图形入口 `gui/src/main.slint` 通过顶部导航切换三页。图像编码页接收图片或文件夹，Rust 后台枚举子目录，每张图启动同目录的 `ipl-image.exe`，停止在两张图之间生效。解码预览页支持拖入 IPL，缩放预览不影响另存的 PNG。设置页通过 `-find-ffmpeg [PATH]` 调用同一 CLI，校验成功后把路径传给各子进程。图片 CLI 参数见[使用说明](docs/image.zh.md)。

裸帧入口 `inkplane.py enc` 逐块调原生编码器，`dec` 根据包头分发。独立无损拖放入口见 `src/ipl_cli.cpp`。原有入口不解析 IPF1。

## 6. 外部依赖

| 依赖 | 来源和连接方式 | 缺失时 |
|---|---|---|
| Python 3.11+、MSVC x64、Windows SDK | Python 官网、Visual Studio 2022/2026，x64 开发者命令行含 cl、lib、fxc | 完整构建不可用 |
| DXC 与 Agility SDK | 普通 DXC 设 `DXC`。LinAlg 用支持 SM 6.10 的 DXC、Agility 1.621.0，设 `IPL_LINALG_DXC`、`IPL_AGILITY_SDK`，传统侧设置 `INK_DXC`、`INK_AGILITY`、`INK_HLSL`，见 build.cmd | 缺 LinAlg 时新编码优先尝试 Vulkan，N17L 解码不可用 |
| Vulkan、glslc | Vulkan SDK，设置 `VULKAN_SDK`，可用 `GLSLC`、`VULKAN_LIB` 覆盖 | 传统和无损构建不带 Vulkan 时改用其他可用路径 |
| libjxl 0.13.0 静态 SDK | [无损构建说明](docs/lossless.zh.md)，设置 `JXL_DIR`，在 x64 MSVC 环境运行 `build-image.cmd` 生成 `ipl-jxl.exe` | 跳过便携版和超大 JXL 回退工具，普通 JXL 仍可使用 FFmpeg |
| HPCM-Large q1 | [依赖和许可](THIRD-PARTY-NOTICES.md)，按 `export.py` 校验原权重，PyTorch/NumPy 仅导出时使用 | 缺模型时对应的神经工作进程无法启动 |
| 外部 FFmpeg 与 FFprobe | `-find-ffmpeg` 按 `IPL_FFMPEG`、文档目录下的 VS-Renderer-GUI 10-full 依赖、PATH、常见安装目录依次尝试两个程序的 `-version`。独立裸帧入口仍用 PATH | 自动查找跳过不可用版本，手选失败不替换当前路径。缺少可用程序时请到设置页指定 |
| NumPy 2.5.5、PyInstaller 6.22.3 | `build-image.cmd` 在本地 Python 虚拟环境安装，生成 EXE 与 `image-runtime` | 无法构建图片 CLI。首次构建建议用 Python 3.12 x64 |
| Rust stable MSVC、Slint 1.19.1 | rustup 提供 Cargo，GUI 依赖固定在 `gui/Cargo.lock`，使用 Winit 软件渲染 | 可单独使用图片命令行 |

## 7. 核心数据

GUI 仅保存经过验证的 UTF-8 绝对路径至 `%LOCALAPPDATA%\InkPlane\ffmpeg.txt`。启动时优先验证该路径，失效则尝试自动搜索。用户重新选择自动搜索且成功后清除手选记录。外部 CLI 单独使用时可设置 `IPL_FFMPEG`，不读取 GUI 偏好。

4:2:0 的色度面向上取整，`ipl_color.py` 在采样前复制奇数边。YUV 420p10 融合 P1 另在 `ipl_planes.py` 将亮度面补至偶数传给 FFmpeg，内层 IPJ 使用补齐尺寸。外层 IPF1 与透明度始终为可见尺寸，读取时兼容旧版未补齐的 IPJ。

模型来源是 `IPL_NEURAL_MODELS` 或 `IPL17-d3d12/native/build/`，由 `tools/build_neural.py` 放入 `build/neural/`。保留 `teacher.pack`、`fast.pack`、`matrix.pack`、`tables.bin` 及相应运行库。码流不重复存储共享模型。

所有新字段按小端读写。旧 N17 的 zBytes 高 10 位为零，解释为原步长。新包高 10 位为步长百分比，低 22 位是 z 字节数。IPN1 保存可见尺寸及 N17。IPJ1 在该布局上增加 ICR3 或 ICR4 恢复表。IPJ2 带通用传统残差包。融合 i2 使用步长 150 的神经底图，并在完整 UHD 420p10 图块用 IPJ3 存储预设 2 残差。其他尺寸使用通用 P2 残差，其他采样或位深走逐分量路径。合成时减 512 并限幅到 10 位。外层包含 CRC32。

IPG2 写入 32 位宽高和标志，随后为可选预览及逐行排列的全尺寸块。每块写长度及带序号和头部的 CRC。带透明度时每块继续使用 [ILA1](docs/lossless.zh.md)。整图输出和独立 Alpha 均可能很大，解码前核对磁盘空间。

L1 和 mmax 在 `src/lossless_blocks.inc` 内部处理 GPU 样本配对。分区可等分时按分区扩展奇数末边，不改码流尺寸。无法等分时内核拟合参数，由 CPU 按原网格生成符号。原有 `legacy_aligned` 仅用于兼容旧 IPG2。

N17 和融合 P1 用 `tensor_version=1` 协商动态尺寸。IPF1 标志位 `0x04` 表示动态布局。分量包使用 N17D（LinAlg）或 N17G（普通 GPU），IPN1、IPJ1、IPJ2 的 RGB 底图使用 N17R 或 N17C。LinAlg 使用 matrix.pack，Vulkan、D3D12、D3D11 使用 teacher.pack。两组熵上下文独立。旧 N17L、N17B、N17F 仍按原格式读取。

读写共用 `ipl_frame.tiles`、`ipl_planes.neural_groups` 和 `strip_layout`。融合保留原分块边界以匹配传统残差。更改拼接顺序或对齐规则须升级格式。运行 `build/image-env/Scripts/python.exe tools/check_n17_backends.py` 检查三后端交叉解码及融合、渐进前缀。

`fusion.Session.tensor` 用会话私有共享内存在 Python 和原生进程间传递单通道或 RGB16。调度见 `IPL17-d3d12/native/dynamic.h`，保留原权重布局及缓冲分配，按实际尺寸裁剪投影、窗口和熵索引。自动编码若动态计算失败，整图重新走兼容后端，解码禁止跨模型回退。

IPF1 记录尺寸、档位、采样、位深、色彩、透明、预览与 CRF。按行写入分块，先写可选预览，再写全图。每条记录保存长度、CRC32 和负载，透明度另存压缩 A16。分量无损的 12、14 位使用 16 位预测器。RGB 原样无损用 IL、ILA1 或 IPG2 保留 8、10 或 16 位。位深从 `image_io.py` 和 `src/ipl_jxl.cpp` 传到 `ipl_image.py`，便携版对应 `src/ipl_input.cpp`。调色板见 `src/lossless_palette.inc`，ILR1 上限和还原见 `src/lossless_raster.inc`。

批量编码的临时目录由 GUI 或 `ipl_image.py` 按批创建。`fusion.Session` 用其中的 `linalg-unavailable` 标记在跨进程调用间跳过已失败的 LinAlg，独立拖放工具在进程内记住设备序号。外部脚本接入见 [目录批量编码](docs/image.zh.md#文件夹批量编码)。

`ipl_image.py::run_folder` 在自动或 D3D12 的传统 420p10 目录模式下限并发，P1 快速档最多两张，P2 最多三张。每个线程独占一个 `inkplane.FineBatch` 管道，互斥范围只覆盖取下一个文件。失败回退后使用新的设备进程。

传统通用档对各面单独调用 IPC1，神经档按各面范围归一化后编码，旧版按固定画布排列色度。融合通用档以独立解码后的神经底图为参考，对每面再编码传统残差。仅 420p10 的传统及融合档使用完整三面联合优化。其他位深和采样复用质量曲线，尚未单独调优。

## 8. 代码边界

`src/ipc1.cpp` 约 3,074 行，`src/ink_speed.cpp` 约 944 行。先定位相应的 .inc、编解码协议与调用方，避免直接重排既有熵模型。新的容器逻辑和工作进程管理各自独立。若原生调度继续增长，先拆命令解析与图像处理。修改 IPC1 也要重建 `ipl-plane.exe`。

## 9. 更新和发布

合并改变目录、构建入口或码流约定时当天同步此图，用户可见变化记入 [CHANGELOG.md](CHANGELOG.md)。

```powershell
python tools/integrate.py check
python tools/integrate.py merge main --build
python tools/integrate.py merge --build
```

远端是 origin，顺序为 main、lossless、neural-intra-codec-ipl17。检查用支持 `merge-tree --write-tree` 的 Git 和本地 Git 身份，临时提交对象只用于累计模拟，不移动分支。遇到冲突会显示路径并终止。需要人工处理时先在干净的 integration 分支按顺序合并相应远端，解决冲突后重建并复测。

完整构建最后由 `tools/stage_dist.py` 暂存 GUI、命令行工具、模型和运行库，生成 ZIP 并校验后一起发布到 `dist/InkPlane-年月日-时分秒-标签-win64/`。构建前可设置 `$env:IPL_DIST_LABEL = 'N17-IPG2'`，默认标签为 `GUI`。每次构建保留旧版，可按目录清理。本机共享工具链入口在工作区根目录的 `Shared/build.cmd`。测试图统一放在仓库外的 `TestImages/`，分支测试输出放在各自的 `Tests/`。清理中间产物前先保留本地配置和模型。

仅改桥接可运行 `build-image.cmd`，仅改界面可运行 `gui\build.cmd`。原生分量工具通过 `tools\build_plane.cmd` 复用主构建产物。完整运行目录应同时保留 `InkPlane.exe`、`ipl-image.exe`、`ipl-jxl.exe`、`ipl-plane.exe`、`ink-d3d.exe`、`ink-vk.exe`、`agility/`、`neural/` 和 `image-runtime/`。GUI 与图片 CLI 同步更新，预览依赖 `-f rgba64le -thumbnail preview.rgba` 和返回的宽高、透明标志、PNG 位深。随 JXL 工具分发 SDK 的许可证。FFmpeg 存放在外部。

合并和构建仅在本地执行，构建失败保留已合并的历史。发布前另外核对权重授权、二进制依赖及设备覆盖。结构或重要决策改变时同步本文件。测试图片、测量报告和开发记录留在仓库外。

## 10. 当前状态

图片 CLI 的 `p1-color`、`p1-pure` 从 `ipl_planes.py` 经 `uhd.PRESETS` 进入 `uhd/__init__.py`。前者经 `pipe` 单网格启用五种颜色场与恢复 3。后者经 `ties` 做区域搜索及边缘恢复，模式 5 必须同时打开 X_AQ 位，组权重乘在区域 λ 上。两者可在完整 UHD 420p10 上走 D3D 或 CPU，单独调用时不进入神经编码。核对实际源文件时按 `uhd/build.cmd` 的 `src → uhd/common → uhd/{ties,pipe}` 覆盖顺序检查。

`ipl_planes.py` 从 IPF1 的 `i1` 分派到 `ipl_adaptive.py`。完整 UHD 420p10 在 R5 和 N17 前先用 P1 单网格搜索纯色、一次平面和二次曲面。跨块复制候选 `p1-ibc` 保留三组复制工具，可对同一组系数试用或关闭去色带。显式 LinAlg 下 P1 用 D3D12，显式 Vulkan 下颜色场与复制用 CPU，跳过其余 P1。整帧和步长 150 的残差可用 `fine-r5`。底图和必要头部已超预算时跳过重建。其他格式沿用 i2。

`ipl_content.py` 按原图采样判断暗部、稀疏着色、纹理和失焦。`shadow_field` 在低反差暗区拟合重叠二次曲面。稀疏着色区比较 1×4、2×2、4×1 色度平均误差，强边原样送入编码器，颜色集中在边缘时加试 `p1-chroma`。失焦通过多尺度亮度、暗部占比和色度突变检查后关闭线条拟合，保留去色带及线条误差保护。跨块复制要求存在重复的高反差 8×8 亮度块。稀疏 Z 独立判断后端能力。

快速补测入口用 `ipl_content.fit_fields` 先对 Y/U/V 分别筛纯色、平面和二次曲面。多网格 P2 的原生层不支持单网格色场，故 `ipl_adaptive.field_candidate` 把拟合图交给 P2 区域量化、复制或模板工具，另保留原图 P2。`ipl_select.choose_v1` 按同分 P2 与起点的较小线条误差设限，返回胜者和每条有效曲线的淘汰原因。只有具备实测夹点的评测流程才调用该选择器。

内部 `fine-template` 在 P2 Fine 中恢复模板预算，`edge-template` 保留同一套工具并启用边缘失真加权。两者都可配合 R5，不改变解码格式。边缘候选更小但重建检查未通过时，若 Q 大于 9 就用更细量化复试一次，仍与原 P2 参照比较。线条掩膜按 10 位原图亮度 3×3 邻域极差大于 80 定义。

离线对比用 `ipl_select.v1_rate` 给同图同配方插值。向 `select_v1` 传入同图同分的 `line_reference` 可排除线条 MAE 缺失或比参照差超过 0.5 dB 的配方。实际命令行按请求的 CRF 比较重建误差，不能用离线最小值代替命令行实测。

`uhd/__init__.py` 的 IRP5 保存两字节 Q 和 P1 内包，先撤销内包的默认后处理，恢复色度后跑原精度 R5 和一次 finish。线条档使用了色度预测变换时，内部 `p1-direct` 另试原始色度。整帧 R5 候选的暗部或色度超限时，`uhd/bias.py` 可拟合固定位置的偏差表，IDB1 仅包一层 IRP5 或 IPR5，计入表开销再复查。

`ipl_phase.py` 处理 240 B 相位校正，`ipl_texture.py` 重排残差，`ipl_hyper.py` 支持 N17R 和 76 B 短头 N17S 的 IZP1 重排。先还原 IPJ 再验 CRC。LinAlg 工作器协商短头与稀疏 Z 编码能力，旧 N17R 仍可读取。

IPJ4 用 `ipl_local.py` 的 120 B 局部表。IPJ5 另带 64、32 或 16 像素亮度偏差网格，或扩展标记。单字节 `0x80` 调用 `uhd/r5.py` 的 DirectML 融合恢复，需要同版 `uhd/fused.onnx`。`0x81` 后跟 `ipl_contour.py` 的六组方向与色度相位系数。IPJ1/3 继续用 468 B 表。

整帧 `fine-template` 在 Fine + R5 原掩码上以预算 2 恢复模板搜索，和常规预算 4 同时竞选。`ipl_adaptive.encode` 按 CRF 和解码误差选实包。离线对照另用 `ipl_select.v1_rate` 按同一源、同一配方的原生 2160p V1 91–97 分实测点，分别插值 93 和 95 分的对数字节。AOM 同法计价。普通候选交给 `select_v1` 按体积选择，同价优先线条误差小者。主动增强须单独检查画质后再入选。

源码构建用 `python -B tools/residual/entropy_build.py hundred` 和 `tools\build_hyper.cmd`，后者将 `hyper.cpp` 与 `local.cpp` 一起编进 `ipl-hyper.dll`。`tools/stage_dist.py` 收入便携包。用 `tools/check_adaptive.py`、`tools/check_hyper.py`、`tools/check_local.py` 验证。

[残差研究地图](tools/residual/README.md) 中的双 95 账本只供历史追溯。旧 IPL17 视口测试、冻结 1080 模型与旧分数续跑入口已停用，历史包仍能用 `finish.py extract` 复解。评分用 `tools/residual/bench.py` 的原生 V1 路径，需全范围和 ADM 1.5H/2160，禁止回退。研究码流依赖本机 R8 和相应权重，发布 CLI 只读图片包。

[静态图片存储能力对照](docs/research/image-storage.zh.md) 记录方向、色彩、元数据与原件归档的现状及验收建议。

R4 便携入口与 lossless 共享 ILS3、JPEG 像素重建、分块设备传递和低指令集解码。修改共享预测器时用两边的便携入口双向核对含透明色的原始像素。

R4 本地版统一入口为 src/ipl_cli.cpp。build.cmd /mini 生成 build/ipl.exe，未在图片入口全局启用 AVX2。decode_cpu.inc 按 CPU 和 XCR0 选档，IPL_SIMD 可设 auto、avx512、avx2、sse2 或 scalar。mmax_model.inc 保持 ILM1 的融合乘加和规约顺序，低档解码较慢，编码跳过需要 AVX2/FMA/F16C 的训练。

|改动位置|用途与限制|
|---|---|
|src/lossless_spatial.inc|ILS1/2 原条带顺序解码。ILS3 写入行边界和三个流的长度，G、R、B 以 16 行为同步单元。异常须唤醒等待者|
|src/decode_bias.inc|16 路上下文的整数更新，计数 254 与 255 对应相同移位。调整顺序须复测旧包|
|src/lossless_blocks.inc|ILB、调色板、空间预测候选比较和 16 位点积。隐藏色参与校验|
|src/decode_png.inc|并行 Sub 与 deflate 段合并。容器字节可变化，保留直通透明度|


传统 `p1-fast` / `p2` 对应 `INKPLANE_SPEED_BUDGET` 4 / 5。原生 YUV420P10 的 D3D12 LinAlg 分析在每块至少 1 Mi 像素时启用方向矩阵。可设置 `INK_D3D12_LINALG=1` 运行 `build\verify.exe`，与标量方向评分对照。图片 CLI 目录编码复用 `batch-fine` 进程。融合残差仍走 P1-GS。L1、mmax 的 GPU 拟合可被网格或调色板路径跳过，L2、L3 为 CPU 路径。

本地集成版，尚未发布。Windows x64 为完整平台。CPU 神经路径调用 Windows WARP。原有 Linux Vulkan 工具保留独立构建方式。Windows 四种 GPU 后端的 N17 和融合 P1 按 256 像素对齐调度，仍预留最大画布的显存。WARP、旧包和外部旧工作进程保留固定画布。全图分块边界独立编码，可能出现接缝。

## 11. 故障排查

| 症状 | 处理 |
|---|---|
| No compatible N17 worker | 检查模型、工作进程、设备和码流类型。N17L 要求可用的 LinAlg |
| 输入大小错误 | 核对宽高、位深和布局。融合 RGB 输入加 `--rgb`，裸 YUV 色度尺寸向上取整 |
| 旧工具无法打开新图片 | IPF1 使用 `ipl-image.exe` 或图形界面的解码预览页 |
| 批量任务重复运行没有生成新文件 | 已存在的输出会跳过，更改质量或采样后改选新的输出目录 |
| 图片入口找不到 FFprobe | 检查指定 FFmpeg 目录，同时保留其共享 DLL 和 ffprobe.exe |
| JXL 探测返回 0×0 或出现 `Picture size ... is invalid` | 检查 `ipl-jxl.exe` 和临时磁盘。FFmpeg 的整帧大小限制与 IPL 单边上限独立。GUI 的“错误详情”显示子进程输出 |
| 无法读预览 | 确认编码时使用 `--progressive`，且已取得完整预览前缀 |
| .part 已存在 | 确认原任务是否仍在运行，另选输出名可保留旧前缀 |
| 链接器无法写 EXE | 结束占用该文件的本地编解码任务后重建 |
| 大图被拒绝 | 整图宽高各限 262144。便携版 `src/ipl_cli.cpp` 超过 5000 万像素或单边超过 65535 时用 `src/ipl_tiles.inc` 写非渐进 RGB/RGBA IPG2，自动模式使用 CPU。单块仍用原校验。便携版输入与 IPL 各限 10 亿字节，PNG 扫描线缓冲受 zlib 32 位长度限制。巨图优先用 GUI 的 `ipl-image.exe` |
| 巨幅图磁盘不足 | 每个 RGB16 像素需 6 B，独立 Alpha 再需 2 B。临时输出和已有目标可能同时占用磁盘 |
