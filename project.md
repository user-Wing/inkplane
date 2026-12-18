# InkPlane Traditional 项目地图

## 1. 发心

这个分支面向动漫帧和插画。目标是让一条跨块轮廓只付一次形状代价，让大片底色、阴影和渐变用少数参数表示，把细节留给残差。
[2026-11-30 八张手稿整理稿](docs/ARCHITECTURE.zh.md)从亮度出发，用清晰度和降噪分析提出线、面和噪声候选。降噪差分里也有发丝、细线和纹理，最终要在原始像素上复核。
实现由画线扩展到台阶、块预测、整数变换、色度预测、上下文算术编码和独立冷解。传统 P1/P2 无需外部神经权重。
成功标准是冻结 1,000 张大开发集的逐图等质体积与端到端编码速度，详见第 10 节。视频预测和神经融合由其他路径承担。

## 2. 快速开始

### 4K 专用路径

`python -m uhd` 调用 `uhd/__init__.py`。`uhd/build.cmd` 在 `build/ties` 和 `build/pipe` 分别组装通用 `src`、共用覆盖文件 `uhd/common` 和该档源码，隔离有语法差异的编译单元。改动共享预测器后请在两个分支分别重编。先运行 `build.cmd`，再运行 `uhd\build.cmd`。

|入口|选择依据|兼容边界|
|---|---|---|
|p1-ties|近似并列的方向候选扩大搜索，逐块选色度修正，使用边缘补偿|IER1 携带参数，内层可选 ILG8，IMH3 使用独立解码器。默认 D3D12，可选 D3D11 和 CPU|
|p2-mix|按平坦度、方向和重复结构选择预测和变换，保留完整概率模型|含周期预测的图片须用匹配的 IPP2 读端|
|p2-pipe|复用决策记录并缩减概率模型|IPE1 标识模型。与 P2-Mix 共享解码器|

`--device auto` 自动选择已编译的后端。P2 构建可选 GLSLC、VULKAN_SDK 及 INK_AGILITY、INK_DXC、INK_HLSL。可用 `INK_NVCC` 指向 CUDA 编译器生成 sm_89 的 `ipl-pipe.cubin`。自动模式在 CUDA 不可用时回退，`--device cpu` 可强制全 CPU。切换分析后端后应重新标定 Q。保留配套程序，只用可信输入。

本机 Windows x64，在分支根的 cmd 运行。独立克隆可用 x64 Native Tools 提示符中的 `build.cmd` 和 `build\verify.exe`。本机 `Tests` 为工作区配置。

```bat
call Tests\env.cmd
call Tests\build.cmd
python inkplane.py enc p1 input.yuv p1.ink --q 124
python inkplane.py dec p1.ink decoded.yuv --workers 16
```

默认输入为单帧 3840×2160、BT.709 全范围、居中色度、平面 Y/U/V、小端 10 位 4:2:0，正好 24,883,200 字节。PNG 不能直接当裸帧；这里的 Q 也不是 AOM CRF。实验布局须配套解码器。另测 P2 时改编码档和输出名。

## 3. 架构决策

|选择|依据和取舍|重估条件|
|---|---|---|
|按原图内容生成候选，重建后择优|单靠方差容易把暗墙、发丝和噪声归成同类。拒绝按文件名配方|新判据通过反例和留出验证|
|参数线、台阶和常规预测竞争|窄笔画与单侧边界的支撑不同。强行追踪所有高光点会放大语法开销|新形状的标记、逃逸和残差合计更小|
|先测等重建重码，再测改变像素的工具|前者可用重建 SHA 复用评分，后者必须重建曲线。单个 Q 不足以比较质量|语法和重建顺序改变|
|P1 搜索压缩上限，P2 独立调度|整图上下文能省码，也可能阻塞并行。跨区共享需计边界与冷启动|确认等质收益与 32 线程基准的速度|

## 4. 目录地图

|修改目标|入口与去向|
|---|---|
|配方、命令、分发|`inkplane.py` → `src/ink_speed.cpp` → `src/ipc1.cpp` 与 `src/encode.inc`|
|线条、台阶、同图复制|`src/step_fit.inc`、`step_model.inc`、`step_refine.inc`、`ibc.inc`、`template_ibc.inc`，参见 [参考索引](docs/LINE-CFL-REFERENCES.zh.md)|
|系数、方向和上下文|`src/rich_ac.inc`、`recode_coeffs.inc`、`projected_sign.inc`、`mrl_model.inc`、`trellis.inc`|
|分区、恢复、封装|`src/region_lambda.inc`、`region_score.inc`、`patch_filter.inc`、`compact_header.inc`，查 [包协议](docs/PROTOCOL.zh.md)|
|构建和检验|`build.cmd`、`src/verify.cpp`、`zlib/`，生成物在 `build/` 和本机 `Tests/bin/`|
|实验判据与反例|[工具来源](docs/Tools-NEW/.md) → 本机 `../Lab/Native4K/`。图集在 `../TestImages/`|

## 5. 入口与查看

本分支使用 CLI。[README](README.md) 列出可调用的档位。GUI 在集成分支。研究时打开 `..\Lab\Native4K\查看.bat`，按倍率或超额字节选图，切换两侧实包与平面。`查看.html` 可离线看原图预览。老图表仅表示对应冻结版本。

## 6. 外部依赖

|依赖|来源与接入|缺失时|
|---|---|---|
|Python 3.11+、MSVC x64、Windows SDK|本机 `Shared\env.cmd` 加载 VS 18 Community、10.0.26100.0，检查 `cl` 和 `fxc`|缺 SDK 无法生成着色器。已有原生程序可单独回读|
|AVX2 CPU、D3D12 设备|CPU 负责码流与解码，`src/direct3d.cpp` 和 HLSL 承担分析|设备不可用时不承诺本分支 P1/P2 可编码|
|FFmpeg、libvmaf 与固定模型|仅用于样本制备、AOM 与验收。模型及指纹在本机 `Native4K/manifest.json` 和 `model.json`|可做字节回归，缺评分不能报告等质倍率|

## 7. 核心数据

输入与原生解码输出都是平面裸帧。量化、分区、头、滤波表、颜色参数及解码所需副流都计入整包。新增布局时同步写入、解码分发、长度、CRC 和旧包回归。[单平面规范](docs/SPEC.zh.md)与当前多平面封装分开读。P21 是本机实验编号，`p1-gt` 等才是本仓 CLI 名。原始图、机器路径、报告、构建缓存不入上游代码。

## 8. 代码拆解

本地快照 `src/ipc1.cpp` 约 3,016 行，`src/ink_speed.cpp` 约 771 行，`src/macro_residual.inc` 约 436 行。首要风险是同一符号的编码、重码和解码条件漂移。新工具把纯预测器、上下文派生与整包选择分开，双端共享定点规则；配方变化留在调度层。表数据不因行数大而拆散。

## 9. 更新与发布

本机 `main` 对应 `github/main`。功能先在本分支做构建和冷解，集成目录独立核对入口与回退。核对工作树与目标差异后再决定提交，发布需单独授权。实验日志、图集和测试产物留在 Lab。协议、目录、主要决策变更当天更新地图和工具索引。

## 10. 当前状态与验收

当前先逐张压过 AOM P4，先查 Top12，再查研究组其余落后图。旧均值与最坏体积门槛停用。P2 吞吐目标仍单独记录。

`inkplane.py enc p1-color` 为独立实验档。`src/color_field.inc` 负责 256→128→64 的颜色树、参数复用与整数回绘，未选区进入原块树。`src/color_finish.inc` 根据解码亮度做细节和渐变恢复。紧凑头 ICRE/F/G/H 依次代表关闭、细节、渐变平滑、渐变抖动，配套内层 IXR9。原 ICR5/8/9 仍可解码。用 `--field-mask` 低五位选择常量、平面、二次、分段和亮度复用，`--field-limit` 测试 64/128/256 上限。`audit` 同时导出各平面块级归一化位数 CSV。CAMBI 对抖动敏感，须并列报告原生 AOM、同后处理和主观细节。

颜色场实验通过 `--color-tune` 选择编码端试验组合（见 `inkplane.py` 的 COLOR_TUNES），与 `--field-mask` 独立。默认不开启。`--color-entropy mix` 直接重编算术符号，`phase` 先用 39 号上下文。均按整包长度回退。梯度、相位和颜色条件见 `rich_ac.inc`、`step.inc` 和 `projected_sign.inc`，整数概率混合见 `color_mix.inc`。单分区紧凑包的 `color-mix 输入 输出` 保留重建像素。ICRE–H 对应 ICRM–P，历史 ICR5 和 ICRL 对应 ICRQ 和 ICRR，后者沿用 lean 斜向预测。仅解码历史 lean，未添加其原图编码入口。

`p1-auto` 从 `inkplane.py::color_policy` 进入。按 17 像素间距采样亮度及色度，在编码前选择固定组合，Q 由调用方提供。暗部和颗粒优先关闭解码恢复，低色偏平坦区按平坦比例选择 lowrd 或 flat4。角度分支在 `macro_residual.inc` 搜索顶边斜率，`encode.inc` 启用，`ink_speed.cpp` 在重编和恢复阶段保留 IXRL 标记。其余分支沿用颜色场实验管线，关闭场模型，使用 39 号重编和概率混合。分类阈值仅在原生 4K 动画小样本上开发。

固定分母为 libaom AV1 all-intra P4，双方同源同栅格、10 位全范围、原生 VMAF v1。优先 95 分，再按 93–97 检验逐点、带内均值和最差点。非支配相邻实测点内插 log 字节，缺测不外推。速度同机同输入同质量、同计时边界，记录总墙钟。独立核查 CAMBI、细线、缓变及色边。

现有 1,146 张是研究组，另有冻结 20 张和追加诊断图。不能从旧组按成绩挑出 1,000 张。下一步先固化目标集有序 ID 和栅格 SHA，再锁定配置跑两档。P21 的 95 分历史数据没有证明当前代码或 P2 速度达标。

## 11. 故障排查

|症状|先查|
|---|---|
|解码长度不符、颜色发灰|宽高、Y/U/V 顺序、全范围和居中采样，勿把评分转换写回输入|
|重码后像素改变|比对第一个出现差异的分区、量化参数、符号顺序与恢复表|
|看图和等质数据不一致|查看当前实际 Q、V1，上下夹点和插值的包长不同|
|移动后脚本找不到数据|运行本机 `Tools/review.py --build` 核验新根映射。保留冻结清单中的旧路径证据|
