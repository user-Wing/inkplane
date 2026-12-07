# IPC1-chroma — InkPlane 独立色度帧内编解码器

单色度平面、C++17、整数解码。不依赖 AV1/AV2 库或辅助文件；解码只需[当前编解码器](<src/ipc1-step-model.exe>)和 IPC1 码流。[ipc1-template.exe](<src/ipc1-template.exe>) 是冻结的 `31493` 对照，[ipc1.exe](<src/ipc1.exe>) 是早期对照。不用 I/Y 或另一色度平面预测当前分量（不做 CfL、MHCCP 或亮度引导重采样）。

## 编译和使用

完整静态图可用配套 FFmpeg 编码，例如 `ffmpeg -i input.png -c:v inkplane -preset p2 -crf 36 output.ic3s`。P1 优先体积，P3 优先速度。CRF 范围为 0–63，0 保留输入像素，36 按 NEW-20Pic 平均 VMAF v1 约 95 校准。[完整图编码器与实测结果](results/new20-presets/report.zh.md)

4K 整图实验可分别调整 Y、U、V 的线条记录，也可用已重建的 Y 预测 U/V。20 张新图上，P2 双候选与亮度 AC 死区的单线程等 95 体积为 AOM P4 的 0.9298×，93–97 整带为 0.9331×。报告附原生编码器、独立解码、线条密度曲线和逐图耗时。[4K 线条与残差实验](results/line-cfl-4k/report.zh.md)

线条记录的密度有一处最优值：越过它再加记录，等质体积回升，而残差位在此之前一直单调下降。`tools/line_density/` 提供完整等质量密度曲线（逐平面拆出线条位/系数位，`density_curve.py`）、自动拐点搜索（`price_search.py`）、分平面调价（`plane_search.py`）、亮度→色度 CfL 消融（`cfl_search.py`）、色度→亮度 c2l 消融（`c2l_search.py` / `build_c2l.py`）、色度→亮度上界（`c2l_bound.py`）与残差位逐语法元素分账（`residual_split.py`、`dc_share.py`）。本机（Ryzen 7 7840HS + Radeon 780M）实测：旧 20 图残差位 9.40→7.34 Mbit（等 95），最优 −4 / 54,832 条 / 0.9953×；4K 20 图残差位 24.74→21.23 Mbit，最优 −16 / 70,588 条 / 0.9277×，**开启 CfL 32×32 后降到 0.9064×（−2.29%）**；分平面仅再省 0.10–0.15%；色度→亮度已实现并验证逐位一致但为净损失（4K +1.07%、旧图 +5.82%）。4K 上 `sign` 占系数位 19.84%、`eob` 占 12.93%，而 DC 符号最多只占系数位 2.71%（每非空块平均 7.34 个非零系数），因此做的是 **AC 符号上下文**：用反向扫描中已编码的三个邻居符号作为上下文，8 个符号上下文替代 2 个，20 图等 95 得 **0.9231×（−0.49%）**；但它与 CfL **不叠加**（组合 0.9077×，CfL 单独 0.9064×），当前最佳配置仍是 stock + CfL 32 = **0.9064×**。本地 AV2/SVT 源码核对显示 CfL 还差 7 项机制，最关键的是 AV2 用 DC_C + alpha*(L - avg_l)（CfL 取代色度 DC 预测），而本项目只是在块预测器之上加修正；anime4k 重建在本机只增加 61-92 ms，但使细节能量上升 1.00-1.72 倍，按现有用法只会让码流更大。[线条密度与拐点报告](results/line-density-4k/report.zh.md)

在 x64 Native Tools Command Prompt 中，使用未设置其他 `IPC1_*` 开关的环境：

```bat
cl /nologo /O2 /EHsc /std:c++17 src\ipc1.cpp /Fe:src\ipc1-local.exe /Fosrc\ipc1-local.obj
set IPC1_RD=1
set IPC1_TRIAL=3
set IPC1_PART_RD=1
set IPC1_PIXEL_RDOQ=1
set IPC1_MIN_LEAF=4
set IPC1_RD_LAMBDA=48
src\ipc1-local.exe enc 617 397 8 24 31493 2 corpus\3_145313417_p0\u444.gray out.ipc1 enc.raw
src\ipc1-local.exe dec out.ipc1 dec.raw
```

这是 v1 无标识的单平面入口。`31493 = 6917 | 8192 | 16384` 加入[纯色度方向模板及 RD 选择](<docs/SPEC.zh.md#47-纯同分量因果方向模板bit8192bit16384>)。旧 `6917` 保留反向系数、[色度近邻](<docs/SPEC.zh.md#56-相邻幅值模板bit2048>)和 [2:1 矩形分块](<docs/SPEC.zh.md#46-矩形终止叶bit4096>)；`2821` 再去掉矩形，`773` 再去掉近邻，`261` 使用旧系数语法。[整数表](<src/tables.inc>)可直接编译；如需再生，用 [tables.py](<src/tables.py>)。

原生 ICtCp 已成码 Ct/Cp，或明确标注 BT.709 的 U/V，用 `enc-tagged` 写 v2：

```bat
src\ipc1-local.exe enc-tagged 69 91 10 25 31493 2 ictcp ct pq limited ct.raw ct.ipc1 enc-ct.raw
src\ipc1-local.exe info ct.ipc1
src\ipc1-local.exe dec ct.ipc1 dec-ct.raw
```

输入输出均为该平面的无符号存储码值。宽高为平面尺寸，不重采样、不转换成 RGB。可用 [IP5C 导入工具](<tools/ip5c_chroma.py>)从已有 `IP5C raw` 提取并压缩两份独立流；无需搬运 I/Y、ICC 或其他画面数据到解码端。细节见[模型说明](<docs/color-models.zh.md>)。

### v3 局部重采样与剪切

同样的 RD 环境，改用 `enc-v3`，在 `QM` 后添加工具字节：`1` 四抽头局部预测、`3` 再允许剪切残差。在 `3` 之上可加 `4` 过共享角续接、`8` 复用同平面邻居方向组和 `16` 已提交右上／左下延展。`15` 只开前两项；实验 `31` 三者全开。包含延展的 `19/23/27/31` 需新版解码器。各档的旧预测回退仍是 `31493/qm2`。用 `IPC1_RAIL_EXTRA_SLOPE=1` 可另试每轴一个变换域斜率；只改变编码搜索。新解码器继续读取已定义的旧码流。

```bat
set IPC1_RAIL_EXTRA_SLOPE=1
set IPC1_STEP_MODE=2
set IPC1_STEP_CARRY=
set IPC1_RAIL_WIDE_SLOPE=
set IPC1_RAIL_TX_SEARCH=
set IPC1_TX_SEARCH=
src\ipc1-local.exe enc-v3 617 397 8 24 31493 2 111 corpus\3_145313417_p0\u444.gray rail.ipc1 enc-rail.raw
src\ipc1-local.exe enc-v3-tagged 69 91 10 25 31493 2 111 ictcp ct pq limited ct.raw ct-v3.ipc1 enc-ct.raw
src\ipc1-local.exe dec rail.ipc1 dec-rail.raw
```

[边界和坐标规则](<docs/SPEC.zh.md#410-局部边界重采样与可选残差剪切v3>)只取当前分量的已重建行列；不读取亮度。`IPC1_RAIL_TRIAL=0` 可作为仍发送选择位但强制旧预测的对照。独立测试见 [原 v3 一致性](<results/experiments/rail-conformance.json>)、[新增跨边及邻居组](<results/experiments/corner-conformance.json>)和 [原生 PQ/HLG 回读](<results/experiments/rail-tagged-ip5c.json>)。

### 可选抗锯齿双色台阶和窄带

在 v3 工具字节的 `3` 系列加 `32`（例如 `15→47`）时，长边 8 或 16 的全可见叶可以编码两色亚像素台阶或窄带，继续保留量化残差。两色和轮廓只拟合当前原生分量，不看 Y/I 或另一色度。包含此位的流需要[新解码器](<src/ipc1-step.exe>)。`IPC1_STEP_MODE=0/1/2` 是编码端对照，可分别关闭候选、只搜台阶、搜台阶和窄带（默认）；即使模式 0 也仍写选择位。IP5C 导入用 `--rail-tools 47 --step-mode 2 --rail-extra-slope` 可明确启用。参见[语法](<docs/SPEC.zh.md#L333-L343>)和[单独步带的实测](<results/experiments/step.zh.md>)。

带 `32` 的工具值再加 `64`（例如 `47→111`）启用[同分量步带邻居模型](<docs/SPEC.zh.md#L345-L356>)；需要[支持 bit64 的解码器](<src/ipc1-step-model.exe>)。`IPC1_STEP_CARRY=1` 或导入时 `--step-carry` 才额外试平移形状；仅使用邻居参数信令不需要该选项。可用 `recode-step-model` 在同重建下切换这个工具位，和旧两个再编码命令可交换。

### 可选 IP8Y-v1 局部共享线

在此前命令的同样环境下，`1797 = 773 | 1024` 允许由编码器按率失真选择 64×16 共享直线。旧 bit16 和 bit1024 不能同时开；目前 bit4096 也不与任一共享线位共用。需要支持局部线的解码器。

```bat
src\ipc1-local.exe enc 617 397 8 24 1797 4 corpus\3_145313417_p0\u444.gray line.ipc1 enc-line.raw
src\ipc1-local.exe dec line.ipc1 dec-line.raw
```

[几何码流](<docs/SPEC.zh.md#38-ip8y-v1-局部共享线bit1024>)与[真实 RD 规则](<docs/SPEC.zh.md#43-rdoq编码端>)分开：`IPC1_PART_RD` 和 `IPC1_PIXEL_RDOQ` 都是默认关闭的编码端开关，解码不需要其环境变量。对照构建 [ipc1.exe](<src/ipc1.exe>) 和 [ipc1-rd.exe](<src/ipc1-rd.exe>) 不应覆盖。

### IP10C 与 SVT-AV2 对照开关

- `64261 = 31493 | 32768` 允许 [IP10C 型像素残差](<docs/SPEC.zh.md#48-同分量自适应像素残差bit32768>)，逐叶和原变换分支比较；`IPC1_ADAPT_TRIAL=0` 保留选择位但不提议新分支。
- `IPC1_TX_SEARCH=1` 在 4×4、8×8 方块的旧语法中试写 DCT-II、DST-VII、恒等，与模板预测联合搜索。[冻结解码器](<src/ipc1-template.exe>)可读取不含 bit32768 的搜索流。
- 两项均支持独立测试与合用。40 dB 验证集的组合在 4:2:0 略省、4:4:4 略增，保留为试验项，不替换 `31493/qm2`。见[消融报告](<results/experiments/ip10-svt.zh.md>)。

[远端边与矩阵消融](<results/experiments/extension.zh.md>)未过预定验证门槛，`31` 不替换 `15`。可选的 `IPC1_RAIL_WIDE_SLOPE=1` 扩展 8/16 长边的斜率/剪切试写，`IPC1_RAIL_TX_SEARCH=1` 补搜方向 8×8 的已有变换，不增加码点。[联合搜索消融](<results/experiments/joint.zh.md>)也未作为推荐加入；下方最终配方从 `15/qm2` 叠加步带与邻居信令，不开启这些搜索。

## 测量与验证

**40 dB 推荐：`v3/tools=111`、`31493/qm2`、真实 RD、`IPC1_RAIL_EXTRA_SLOPE=1`、`IPC1_STEP_MODE=2`，不启用 `IPC1_STEP_CARRY`。** 相对冻结 AOM P4，4:4:4 和 4:2:0 全量等质几何比分别是 **1.19400×（74/96）**、**1.06773×（83/96）**，覆盖不变，均低于 1.20×；比 [tools=15](<results/experiments/corner-full-all-40dB.json>) 省 **1.42% / 3.44%**。完整字节合计比分别为 1.14852× / 1.07870×。单列的留出 4:4:4 为 **1.23437×（26/32）**，没有达线；留出 4:2:0 为 **1.11493×（29/32）**。这不是每张图都达标的保证。[三档和留出报告](<results/experiments/step-model.zh.md>)、[40 dB 原始质量点](<results/experiments/step-neighbor-model-all-40dB.json>)及[复算工具](<tools/step_model_report.py>)可复核。[IP8Y 共享线](<results/experiments/local-line.zh.md>)仍可独立使用。

```bat
python tools\conformance.py --exe src\ipc1-local.exe
python tools\tagged_conformance.py --exe src\ipc1-local.exe --flags 31493 --ip5c ..\IPL5-native\qa\pq.ipl ..\IPL5-native\qa\hlg.ipl
python tools\step_model_conformance.py --exe src\ipc1-local.exe
python tools\step_model_report.py --verify-live-source --out step-model-recheck.md
python tools\stack_compare.py --reference results\experiments\corner-full-all-40dB.json --exe src\ipc1-local.exe --split all --collect-rect-cost --rail-tools 111 --rail-extra-slope --step-mode 2 --label step-neighbor-model --out step-neighbor-model-local-40dB.json
```

只在双方夹住目标 dB 时计算完整文件字节比，在原始实点之间对 `log(B)` 内插。[反向系数配对](<results/experiments/reverse-v1.zh.md>)固定 Q 与重建；[真实 RD 评测](<tools/rd_trial.py>)和[增量等质对照](<tools/stack_compare.py>)允许新旧 Q 不同，分别报候选覆盖与三方交集。原始点及排除原因保留。

| 入口 | 内容 |
|---|---|
| [C++ 实现](<src/ipc1.cpp>)、[码流规范](<docs/SPEC.zh.md>) | 预测、变换、熵编码、v1/v2/v3 头部 |
| [测量协议](<docs/PROTOCOL.zh.md>)、[冻结语料 manifest](<corpus/manifest.json>) | AOM libaom P4 锚点、质量匹配、语料 SHA |
| [项目状态](<docs/STATUS.zh.md>)、[差距与下一步](<docs/GAP.zh.md>) | 哪些已经验证，哪些还未达标 |
| [SVT-AV2 工具映射](<docs/INTRA-TOOLS.zh.md>) | 本地源代码的参考点、IPC1 近似及有亮度依赖的排除项 |
| [配置](<profiles.json>)、[逐点采集](<tools/sweep.py>) | 保留旧配置，记录新语法独立重建、哈希和编码/解码时间 |
| [色彩回读证据](<results/experiments/ip10-svt-tagged-v2.json>) | BT.709 及原有 IP5C PQ/HLG 测试样本的原生单平面编解码 |

研究实现，仅对可信本地输入做测试。没有外部标准位精确兼容、面向不可信流的安全审计或 HDR 输出显示的承诺。
