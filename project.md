# InkPlane 合并版项目地图

## 1. 目标

让传统有损、RGB 无损和 IPL17 神经编码在同一工作区持续合并、构建和互操作。
用同一批原生 4K 图按等质量比较完整包长与耗时，保留三条路径单独验证的能力。
单图编解码是边界，训练、视频、外部评分器和测试图集不进入代码仓。

## 2. 快速开始

在 Windows x64 下运行 `build-all.cmd`。已配置机器会读取不入库的 `build/env.cmd`、`build/neural-env.cmd`。新机器依照第 6 节设置依赖后运行，首次导出模型可用 `python IPL17-d3d12/native/export.py hpcm-large-0.013.pth`。

- `python tools/check_progressive.py` 只测容器，无需设备。
- `python tools/check_devices.py` 使用模拟工作进程检查设备顺序、错误回退及码流匹配。
- `python tools/check_merge.py -v` 运行合并入口端到端自测，要求完整的 LinAlg 构建、模型和 FFmpeg。
- 遇到构建目录缺模型、裸帧布局错误或编译时 EXE 被占用，先查第 11 节。

## 3. 关键决策

| 选择 | 原因及未选方案 | 重估条件 |
|---|---|---|
| 独立仓库和本地 integration 分支 | 保留三个上游提交为祖先，避免每次复制覆盖或污染原工作树 | 上游分支改名或重写历史 |
| IPG2 外层分块 | 原包尺寸字段多为 16 位，N17 图固定为 4K。直接扩大字段会破坏旧包兼容 | 新模型原生支持动态图尺寸 |
| IPJ1 联合恢复、IPJ2 另存真实传统残差 | 单纯调小神经量化步长会遇到质量上限。恢复参数只有 468 字节，高质量时才付出完整传统编码开销 | 更换模型、步长或恢复器 |
| 录入实际神经码流类型 | N17L 与 N17B 的熵上下文不通用，禁止解码时按设备强行跨格式 | 新后端确认可逐符号互解 |

## 4. 目录地图

| 位置 | 职责 |
|---|---|
| `inkplane.py` | 裸帧命令、设备调度、传统配方、透明度和多块读写 |
| `fusion.py` | IPL17 常驻会话、色彩转换、补边裁切、联合层封装 |
| `progressive.py` | 大图按行寻址、预览和逐块 CRC |
| `src/ink_speed.cpp`、`src/encode.inc`、`src/ipc1.cpp` | 原生命令、传统有损与熵编解码 |
| `src/patch_filter.inc`、`src/frame_alpha.inc` | 联合恢复滤波、单块透明封装 |
| `src/lossless*.inc`、`src/mmax*.inc` | 常规与神经无损 |
| `src/direct3d.cpp`、`src/lossless_vulkan.cpp` | 传统分析和无损设备实现 |
| `IPL17-d3d12/native/` | 神经工作进程、着色器、模型导出工具 |
| `IPL15-baseline/official/` | 模型定义、熵编码源及研究工具 |
| `tools/`、`docs/`、`zlib/` | 构建和合并检查、协议与历史报告、压缩依赖 |

## 5. 入口与操作流

无独立图形界面。主入口 `inkplane.py enc` 逐块调原生编码器，`dec` 根据包头分发。独立无损拖放入口见 `src/ipl_cli.cpp`，只处理标准小图和单帧无损包。原生 CLI 与 C 接口不自行解释 IPG2、IPJ1 或 IPJ2。

## 6. 外部依赖

| 依赖 | 来源和连接方式 | 缺失时 |
|---|---|---|
| Python 3.11+、MSVC x64、Windows SDK | Python 官网、Visual Studio 2022/2026，x64 开发者命令行含 cl、lib、fxc | 完整构建不可用 |
| DXC 与 Agility SDK | 普通 DXC 设 `DXC`。LinAlg 用支持 SM 6.10 的 DXC、Agility 1.621.0，设 `IPL_LINALG_DXC`、`IPL_AGILITY_SDK`，传统侧设置 `INK_DXC`、`INK_AGILITY`、`INK_HLSL`，见 build.cmd | 缺 LinAlg 时新编码优先尝试 Vulkan，N17L 解码不可用 |
| Vulkan、glslc | Vulkan SDK，设置 `VULKAN_SDK`，可用 `GLSLC`、`VULKAN_LIB` 覆盖 | 传统和无损构建不带 Vulkan 时改用其他可用路径 |
| libjxl 0.13.0 静态 SDK | [无损构建说明](docs/lossless.zh.md)，设置 `JXL_DIR` | 跳过便携版 |
| HPCM-Large q1 | [依赖和许可](THIRD-PARTY-NOTICES.md)，按 `export.py` 校验原权重，PyTorch/NumPy 仅导出时使用 | 缺模型时对应的神经工作进程无法启动 |
| FFmpeg | PATH 下可用的 ffmpeg，需 rawvideo、scale、blend。通过本机进程传递单帧文件 | P1 色彩转换或残差处理不可用，原始 N17 不依赖它 |

## 7. 核心数据

模型来源是 `IPL_NEURAL_MODELS` 或 `IPL17-d3d12/native/build/`，由 `tools/build_neural.py` 放入 `build/neural/`。保留 `teacher.pack`、`fast.pack`、`matrix.pack`、`tables.bin` 及相应运行库。码流不重复存储共享模型。

所有新字段按小端读写。旧 N17 的 zBytes 高 10 位为零，解释为原步长。新包高 10 位为步长百分比，低 22 位是 z 字节数。IPN1 保存可见尺寸及 N17。IPJ1 在该布局上增加 ICR3 或 ICR4 恢复表。IPJ2 还带 P1-GS 传统残差包，合成时减 512 并限幅到 10 位。外层包含 CRC32。

IPG2 写入 32 位宽高和标志，随后为可选预览及逐行排列的全尺寸块。每块写长度及带序号和头部的 CRC。带透明度时每块继续使用 [ILA1](docs/lossless.zh.md)。整图输出和独立 Alpha 均可能很大，解码前核对磁盘空间。

## 8. 代码边界

`src/ipc1.cpp` 超过千行，`src/ink_speed.cpp` 接近千行。先定位相应的 .inc、编解码协议与调用方，避免直接重排既有熵模型。新的容器逻辑和工作进程管理各自独立。若原生调度继续增长，先拆命令解析与图像处理。

## 9. 更新和发布

```powershell
python tools/integrate.py check
python tools/integrate.py merge main --build
python tools/integrate.py merge --build
```

远端是 origin，顺序为 main、lossless、neural-intra-codec-ipl17。检查用支持 `merge-tree --write-tree` 的 Git 和本地 Git 身份，临时提交对象只用于累计模拟，不移动分支。遇到冲突会显示路径并终止。需要人工处理时先在干净的 integration 分支按顺序合并相应远端，解决冲突后重建并复测。

合并和构建仅在本地执行，构建失败保留已合并的历史。发布前另外核对权重授权、二进制依赖及设备覆盖。结构或重要决策改变时同步本文件。测试图片、测量报告和开发记录留在仓库外。

## 10. 当前状态

本地集成版，尚未发布。Windows x64 为完整平台。CPU 神经路径调用 Windows WARP。原有 Linux Vulkan 工具保留独立构建方式。单块原生 N17 始终使用 3840×2160 画布，小图补边成本不随面积等比例降低。全图分块边界独立编码，可能出现接缝。

## 11. 故障排查

| 症状 | 处理 |
|---|---|
| No compatible N17 worker | 检查模型、工作进程、设备和码流类型。N17L 要求可用的 LinAlg |
| 输入大小错误 | 核对宽高、位深和布局。融合 RGB 输入加 `--rgb`，裸 YUV 色度尺寸向上取整 |
| 无法读预览 | 确认编码时使用 `--progressive`，且已取得完整预览前缀 |
| .part 已存在 | 确认原任务是否仍在运行，另选输出名可保留旧前缀 |
| 链接器无法写 EXE | 结束占用该文件的本地编解码任务后重建 |
| 巨幅图磁盘不足 | 每个 RGB16 像素需 6 B，独立 Alpha 再需 2 B。临时输出和已有目标可能同时占用磁盘 |
