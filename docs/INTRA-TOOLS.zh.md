# 帧内工具映射：本地 SVT-AV2 参考中可独立用于纯色度的部分

本文回答一个问题：**在"单平面、无亮度、无同帧另一色度分量"的约束下，本地
SVT-AV2/AVM 参考里哪些帧内与系数语法可以取用，IPC1 现在各处于哪一档。**

只讨论因果可解码（解码端只用已重建样本与已编码符号）的部分。本文只做映射与
优先级，并按要求在第 5 节给出系数上下文的候选方案；所有数字都来自仓库内已有产物。

参考版本与阅读范围（本地，未联网）：

- `C:\Private\ffmpeg-native\deps-full\AV2\svt-av2\Source\Lib\EntropyCoding\coeff_syntax.c`
  （系数语法与上下文推导的完整实现，逐条对应 AV2 规范 5.20.7.27 / 8.3.2）
- `...\svt-av2\Source\Lib\EntropyCoding\coeff_syntax.h`（冻结配置与接口）
- `...\svt-av2\artifacts\inter-research\inter-20261028\docs\coeff-syntax.md`
  （逐条规范论证，含 chroma 专用公式）
- `...\AV2\avm\av2\common\txb_common.h`（AVM 原始上下文模板，用于交叉核对）
- `...\svt-av2\Source\Lib\Prediction\intra_prediction.c/.h`（帧内预测原语与色度分支）
- `...\AV2\avm\av2\common\reconintra.c`、`decoder\decodetxb.c`、`encoder\encodetxb.c`
  （用于确认"某工具是否只作用于亮度"）
- IPC1 实现：`src/ipc1.cpp`，规范文本 `docs/SPEC.zh.md`，实测 `results/`

行号以 2026-12-02 16:2x 的工作副本为准；**函数名是权威定位**，行号会随
`src/ipc1.cpp` 的并发编辑漂移。

---

## 1. 筛选判据

一个 AV2 工具在本文中被标为"可用于独立色度"，需要同时满足三条：

1. **不读亮度**：不读共址 Y 的重建/源、不读 Y 的语法（模式、角度、变换类型）。
2. **不读同帧另一色度分量**：不读 U 去预测 V（或反之）的当前/后缀样本，
   不依赖"U 是否非零"这类跨分量符号。
3. **只读因果第 N 邻域**：above/left 已重建样本与已编码的块内系数，且在
   4:4:4 与 4:2:0 两种几何下语义相同（只是平面尺寸不同）。

任一不满足即列入第 3 节的排除清单——**排除不是"AV2 没有"，而是"取用会把亮度
或跨分量依赖偷偷带进码流"**，而 IPC1 的立身之本恰是这两条都不做。

---

## 2. 亮度依赖排除清单（AV2 侧证据）

| 工具 | 关键证据（本地路径） | 为什么不能取用 |
|---|---|---|
| DIP（data-driven intra prediction） | `avm\av2\common\reconintra.c:1109` `use_intra_dip = mbmi->use_intra_dip && plane == PLANE_TYPE_Y`；`intra_dip.h` 的整数矩阵按 8×8/16×16/32×32/64×64 训练 | 硬编码 `plane == Y`，且特征向量来自亮度参考行 |
| CfL（显式/隐式） | `svt-av2\Source\Lib\Prediction\intra_prediction.c:824` `intra_cfl_predict`，`cfl_sample()` 直接采样共址 Y | 预测值 = α·Y + DC，纯亮度推导 |
| MHCCP | `...\mhccp_prediction.c:51` `collect()` 同时填 `refs->y` 与 `refs->uv`，`derive()` 用 Y 做 3×3 最小二乘拟合 UV | 需要共址 Y 与 UV 联合训练 |
| MRLS（多参考行） | `intra_prediction.c:996` `svt_av2_intra_mrls_predict` 入口断言 `block->plane != 0u → INVALID`；AVM `reconintra.h:228` `mrl_index = (plane == AVM_PLANE_Y ? mbmi->mrl_index : 0)` | 规范层面就是亮度专用 |
| FSC / IDTX-intra 跳过编码 | `reconintra.h:102` `allow_fsc_intra()` 只在 `enable_idtx_intra && !is_inter` 下；`blockd.h:3084` `is_fsc` 要求 `plane_type == PLANE_TYPE_Y`；`use_inter_fsc()` 亦要求 `PLANE_TYPE_Y` | 色度只能继承 IDTX 变换类型，不含 FSC 残差语法 |
| TCQ | `quant_common.h:77` `tcq_enable()`：`dq_en &= plane == 0` | 显式 `plane == 0` |
| Parity hiding | `decodetxb.c:790` `enable_parity_hiding = ... && plane == PLANE_TYPE_Y && ...` | 显式亮度专用 |
| CCTX（跨色度分量变换） | `avm\av2\encoder\encodetxb.c:752` 只在 `plane == AVM_PLANE_U` 写 `cctx_type`，`av2_txfm.h:47` 需要 U/V 成对旋转 | 需要同一块的 U 与 V 联合；IPC1 每次只编码一个平面 |
| Palette | `avm\av2\common\blockd.h:3372` `av2_allow_palette()` 要求 `plane_type == PLANE_TYPE_Y` | 显式亮度专用 |
| 64×64 变换实编码 | `coeff_syntax.c:99-106` `adjusted_dim/height` 把编码网格钳到 32×32；`coeff_syntax.h:117` `av2_get_max_eob = min(w,32)*min(h,32)` | 不是"亮度依赖"，但取用会引入 64 网格与裁剪语义；IPC1 上限 32 已足够 |

> 备注：IBP（intra bi-prediction）在本地 `reconintra.c:1127-1142` 未写 plane 限制，
> 但它是"方向预测 + DC 二次预测的加权混合"，收益依赖方向预测质量；本文**未核实**
> 它在纯色度低码率下的实际使用率，因此不列入推荐，也不需要先做。

---

## 3. 色度可独立使用的帧内工具（预测侧）

IPC1 已有的一套（DC/V/H/Paeth/SMOOTH/SMOOTH_V/SMOOTH_H、6 方向、边界拟合、
共享直线、仿射平面）**在语义上已经覆盖 AV2 的色度可用预测集合**，且 IPC1 的
方向模式用整数投影（`dirPred`），与 `svt_av2_intra_directional_predict_tools()`
的两抽头色度插值（`intra_prediction.c:656-659`）不是同一件事，但也不需要抄：
IPC1 的 6 个方向已按 `DIRNUM/DIRDEN` Q6 固定，实测在纯色度上净收益为负或近零
（`docs/DIAGNOSIS.zh.md` §3、`docs/GAP.zh.md` §7）。

目前直接证据最强的是熵编码侧。上述对照只否定 IPC1 当前固定投影/整套工具组合的净收益，不等于否定 SVT 的色度插值、自适应方向和更准确 RD。第 5 节给出与已有分块决策可分离的熵编码候选。

---

## 4. IPC1 现状逐项标记

标记：**已有**=实现并进入码流；**近似借鉴**=思想来自 AV2 但语法/上下文是 IPC1
自造，字节流不兼容；**未实现**=参考里有、IPC1 没有；**刻意排除**=有亮度或跨分量
依赖，或已实测负收益而主动不做。

| 项 | 标记 | IPC1 位置 / 依据 |
|---|---|---|
| DC / V / H / Paeth / SMOOTH×3 | 已有 | `src/ipc1.cpp` `M_DC..M_SMOOTH_H`（枚举 `Pic` 内）+ `pred()` |
| 6 个方向（45/67/113/135/157/203） | 已有 | `dirPred()`；`DIRNUM/DIRDEN` 常量；[表生成](<../src/tables.py>) |
| 纯色度方向模板 bit8192/16384 | 已实现 | 参考 [SVT-AV2 色度两抽头投影](<C:/Private/ffmpeg-native/deps-full/AV2/svt-av2/Source/Lib/Prediction/intra_prediction.c#L626-L659>)，IPC1 以同分量已重建双边模板选择 Q4 角度，不从 Y 继承角度；支持方／矩形。见[规范](<SPEC.zh.md#47-纯同分量因果方向模板bit8192bit16384>) |
| 有限边界拟合（8 形状） | 已有 | `boundLevels()` + `sideOf()`，flag bit8 |
| 冻结 IP8Y-v1 局部共享直线 | 已有 | [bit1024](<SPEC.zh.md#38-ip8y-v1-局部共享线bit1024>)；`localTile()`/`codeStripe()`/`linePred()`。旧整幅 64 列实现另由 bit16 保留 |
| 因果邻域仿射平面 | 已有 | `planarFit()`/`planarPred()`，flag bit128 |
| 隐式模式（不写模式符号） | 已有 | `derivedMode()`/`nbrMode()`/`modeMap`，flag bit256；实测单图 2.32×→1.88×（`docs/GAP.zh.md` §4） |
| 4/8/16/32 DCT-II、4/8 DST-VII、恒等 | 已有 | `fwdTx()`/`invTx()`/`txMats()`，见[整数表](<../src/tables.inc>) |
| 小方块联合预测/变换搜索 | 近似借鉴，试验 | [SVT-AV2 试选与联合预测](<C:/Private/ffmpeg-native/deps-full/AV2/svt-av2/Source/Lib/Encoder/rd_frame.c#L3178-L3204>)；IPC1 只用本平面、既有符号和整数表，4/8 方块尝试三种变换；不是 SVT 转换类型继承。 |
| IP10C 局部重采样及残差对齐 | 亮度算法的同分量适配，v3 | [IP10C 上/左边界核](<../../IPL10-residual/predictC10.inc#L8-L11>)和[剪切残差坐标](<../../IPL10-residual/predictC10.inc#L26-L27>) → [IPC1 `rail.inc`](<../src/rail.inc>)；只用当前分量因果边。与 SVT 启发的模板和矩形同栈按率失真竞争。 |
| SVT 式过角投影 / 邻居方向复用 | 同分量适配，v3 候选 | [跨边](<C:/Private/ffmpeg-native/deps-full/AV2/svt-av2/Source/Lib/Prediction/intra_prediction.c#L637-L659>)改用 IPC1 Q3 双边及四抽头；[IPC1 邻居方向组](<SPEC.zh.md#410-局部边界重采样与可选残差剪切v3>)来自当前平面已提交叶而非 Y 共址语法，复用轴/坡/剪切，不预设为码率收益。 |
| IP10C 抗锯齿台阶／窄带 | 同分量适配，v3 选配 | [IP10C 原始步带和拟合](<../../IPL10-residual/predictC10.inc#L1-L7>) → [整数预测与码流](<../src/step.inc>)、[当前色度梯度拟合](<../src/step_fit.inc>)；采用因果颜色锚和原生位深量化级，保留 DCT 残差。不是亮度导出形状；[验证报告](<../results/experiments/step.zh.md>)未改变默认。 |
| 同分量步带邻居信令 | v3 `tools & 64` | [绝对相位平移和夹取](<../src/step_model.inc>)接续已提交的当前分量形状，与亮度无关；[完整字节配对与真实搜索](<../results/experiments/step-model.zh.md>)分别衡量熵编码与重做决策。 |
| IP10C 像素残差 bit32768 | 亮度算法的同分量适配，试验 | [IP10C 邻值/有界 Rice](<../../IPL10-residual/adaptive10.inc#L1-L6>) → [IPC1 色度整数实现](<../src/adaptive.inc>)；不需要亮度、外挂层或其他色度面。与变换分支竞争，按真实代价提交。 |
| 频率加权量化 qm 0..7 | 已有 | `qsFor()`；`src/tables.py`；约 5%（`docs/GAP.zh.md` §4） |
| 像素 RDOQ | 近似借鉴 | `pixelQuant()`：试写候选量级，反量化、整数逆变换及裁剪后用实际 SSE 与区间率。旧 `rdoq()` 是冻结对照；两者都不是 AV2 trellis 或 AV2 语法 |
| 四叉树 32/16/8/4 | 已有 | `node()`/`partEstimate()` |
| 2:1 矩形终止块 bit4096 | 已实现 | 借鉴 [SVT-AV2 轴向分解](<C:/Private/ffmpeg-native/deps-full/AV2/svt-av2/Source/Lib/Common/block_geometry.c#L828-L846>)与 [DCT 分离变换](<C:/Private/ffmpeg-native/deps-full/AV2/svt-av2/Source/Lib/Transform/transform.c#L914-L942>)，不从亮度映射色度形状；两个矩形各用因果 DC 和本分量残差。见[规范](<SPEC.zh.md#46-矩形终止叶bit4096>)和[形状税对照](<../results/experiments/rect.zh.md>) |
| 12-bit 二元算术编码、480/800 上下文 | 已有 | `AC`（`bit()`/`fixed()`/`flushEnc()`），上下文表 `src/ipc1.cpp:132-161`；bit512 时为 `NCTX_REV=800` |
| 截断二进制码 | 近似借鉴 | `truncCode()`；AV2 的 EOB 是分组令牌 + `eob_extra`，不是同一套 |
| **反向系数语法 bit512（分组 EOB + 反扫描 + 3-tap 幅值 + 0/1/2/3+ 基级）** | **已实现（近似借鉴）** | [codeReverseCoeff](<../src/ipc1.cpp#L772-L812>)，上下文 `CX_REV_*`（480..799）。EOB 二元化、频带、基级、尾部均为 IPC1，**不是 AV2 码流**。见[规范](<SPEC.zh.md#55-反向系数bit512>) |
| **色度近邻幅值 bit2048** | **已实现** | 轴向步长由 2 改 1，和一个右下抽头组合；偏移与 [SVT-AV2 前三个色度抽头](<C:/Private/ffmpeg-native/deps-full/AV2/svt-av2/Source/Lib/EntropyCoding/coeff_syntax.c#L50-L57>)相同，其他公式仍用 IPC1。见[可逆与真实 RD 消融](<../results/experiments/near.zh.md>) |
| 块内 prevSign 符号预测 | **未实现（已撤）** | 试验撤回，不作为已交付；当前符号仍是按 zigzag 位置二分的 `cxSign()` |
| AV2 的 `eob_pt_*` 分组令牌 | 未实现 | `eob_pos_token()`/`k_eob_group_start`（`coeff_syntax.c:385`）在 IPC1 无对应；当前是 `CX_REV_EOB_PREFIX` 的逐位一元码 |
| AV2 的 `eob_ctx` / `lower_levels_ctx_eob` | 未实现 | `coeff_syntax.c:246`、`:799`；IPC1 的 EOB 位置没有按 EOB 大小分上下文 |
| AV2 的 `coeff_br` 二级幅值上下文 | 未实现 | `br_ctx_2d()`（`coeff_syntax.c:320`）；IPC1 的"3+"尾部用 `codeMagnitude()`，上下文按频带 |
| AV2 的 above/left 单元级 `culLevel`/DC 符号历史 | 未实现 | `all_zero_ctx_luma`/`or_edge`/`dc_sign_ctx_of`（`coeff_syntax.c:620/648/343`）与写回 `:1220-1246`；IPC1 的 `nbrCtx()` 只有"邻块是否有非零"的 0/1/2 占用类 |
| AV2 的 LF/HF 分区上下文 | 部分近似 | AV2 `lf_limits_2d` 色度阈值 `row+col < 1`（`coeff_syntax.c:240-243`，`SVT_AV2_LF_2D_LIM_UV=1`）；IPC1 用 diag 频带 `0..3/4/5/6/7`，更粗但同向 |
| DIP / CfL / MHCCP / MRLS / FSC / TCQ / parity hiding / CCTX / palette | 刻意排除 | 见第 2 节 |

**当前实测（bit512 相对旧语法，相同重建字节）**，`results/experiments/reverse-v1-tagged-build-all.json`：

| 几何 | n | 旧/AOM | bit512/AOM | bit512/旧 | 改善/变差 |
|---|---:|---:|---:|---:|---:|
| 4:4:4 | 74 | 2.286 | **1.947** | 0.852 | 74 / 0 |
| 4:2:0 | 81 | 2.216 | **1.909** | 0.862 | 81 / 0 |

单平面成本分解（`results/experiments/cost-u444-q24-261.json` vs `cost-u444-q24-773.json`）：
`3_145313417_p0:u444` 从 3011 B 降到 2573 B，其中 `sig` 10092→7694 理想比特、
`low` 1354→427，`sign` 几乎不变（4291→4291）。**结论：bit512 的收益来自
"显著性不逐位编码 + 尾部低位更便宜"，符号位目前是最大的单项开销之一。**

---

## 5. 三个可落地的系数上下文方案（优先顺序）

三个方案都满足第 1 节三条判据，互不冲突，可分别开关。方案 A 已落地；B 与 C 是
剩余空间里最直接的两块。

### 方案 A（已实现）：块内反向 3-tap 幅值能量

- **状态**：`uint8_t levels[n*n]`，只在 `codeReverseCoeff()`（`src/ipc1.cpp:592`）
  栈上，零初始化；`levels[idx] = min(3, m)`，`m` 是已重建的量化幅值。
- **上下文**：
  ```
  band   = diag<=3 ? diag : diag<=5 ? 4 : diag<=8 ? 5 : diag<=12 ? 6 : 7
  step   = bit2048 ? 1 : 2
  energy = min(4, L(u+step,v) + L(u,v+step) + L(u+1,v+1)) // 越界取 0
  ctx    = CX_REV_BASE + (((n>=16 ? 8 : 0) + band) * 5 + energy) * 3
  ctx  : abs>0（EOB 位置省略）
  ctx+1: abs>1
  ctx+2: abs>2 → 再用 codeMagnitude(abs-2, min(5, band))
  ```
- **规模**：`2 尺寸类 × 8 频带 × 5 能量 × 3 判决 = 240` 上下文。bit512 总上下文
  `NCTX_REV = 800`（旧 480 + EOB 前缀 40 + EOB 低位 40 + 基级 240），所以基级占
  全部可用上下文的 30%，是当前最大的单项。
- **对照 AV2**：AV2 色度在 LF 用 `get_nz_mag_lf_chroma()`（3 抽头，`clip_max5`），
  HF 用 `get_nz_mag_chroma()`（3 抽头，`clip_max3`），再 `ctx=(mag+1)>>1` 后经
  `uv_ctx_2d()` 钳到 `min(ctx,3)`（U）或 `+4`（V）。IPC1 直接保留能量值 0..4 而不
  折叠，且把 U/V 同码（单平面），这是有意的简化。
- **可做的增量（成本低、可先试）**：
  1. 能量模板从 3 抽头扩到 5 抽头 `{(0,1),(1,0),(1,1),(0,2),(2,0)}`（AV2 亮度模板，
     但只读已访问的块内系数，仍无亮度依赖）。IPC1 反向扫描时 `(0,1)`/`(1,0)`/`(1,1)`
     已访问，`(0,2)`/`(2,0)` 也已在更早的扫描步访问，语义合法。
  2. `levels[]` 的钳位从 `min(3,m)` 提到 `min(5,m)`，让能量对大幅值更敏感（对应
     AV2 LF 的 `clip_max5`）。注意上下文数不增，只改能量分布。
  3. 频带合并/拆分的粒度实验：当前 8 带，可对 4/8 块用更少的带（块小，diag 上限低，
     高位带永远取不到，是白付的上下文数）。

### 方案 B（最高优先，未实现）：跨块 above/left 单元级 level 与 DC 符号历史

这是 `docs/GAP.zh.md` §5/§6 点名的缺口，也是 AV2 色度上下文里 IPC1 完全没有的部分。

- **AV2 做法**（可直接照抄语义，不抄 CDF）：每个平面维护两份按 4×4 单元索引的数组
  `above_level[]/left_level[]`（`culLevel = min(4, Σ|level|)`）与
  `above_dc[]/left_dc[]`（DC 符号类别 0/1/2）。块末写回（`coeff_syntax.c:1220-1246`），
  块首用一个邻块取值：
  - `all_zero`/CBP：色度用 `or_edge()` 把 `level|dc` 沿边 OR 起来，
    `ctx = (above!=0) + (left!=0)`，V 再加 3（块比变换大）与 6（U 非零）
    （`coeff_syntax.c:736-762`）。
  - DC 符号：`dc_sign_ctx_of()`（`:343`）把 above/left 的 `±1` 求和，
    负/零/正 → 3 个上下文。
- **映射到 IPC1**（最小改动）：
  - 复用已有的 `nz` 数组（声明 `src/ipc1.cpp:170`、分配 :193，按 4×4 单元、
    已经按块写入 0/1）旁边的空间，**再加两个同样尺寸的 `uint8_t` 平面**：
    `lvAbove/lvLeft`（按单元存 `min(4,块内 Σ|m|)`）与 `dcSign`（0/1/2）。写回点放在
    `codeLeaf()` 末尾（`codeReverseCoeff()` 返回之后），解码端与编码端共用同一处。
  - `cxCbp(g,s)` 的 `g` 现在是 `nbrCtx()` 的三档占用类；换成
    `min(3, above_cul + left_cul)` 或 `(above_any + 2*left_any)`，上下文数
    从 `3×4=12` 扩到 `4×4=16`，增量 4。
  - 符号：把 `cxSign(idx)`（`src/ipc1.cpp:664` 处使用）从"DC/AC 二分"改成
    "DC 用 3 个邻居符号上下文、AC 仍 2 个"，只影响 `idx==0` 的那一个系数。
    注意：**不要**重新引入 prevSign（已撤回）。
- **为什么优先**：单平面成本分解（`3_145313417_p0:u444`，bit512 那一档）显示
  `sign` 约 4291 理想比特，占 payload 20400 bit 的 **21%**，而 `sig` 在 bit512 后
  已降到 7694、`low` 只剩 427。DC 符号在纯色度平面上空间相关性强（AOM 的 DC 差分
  熵 6.5 bit 的观察见 `docs/GAP.zh.md` §5 第 3 条），这是目前唯一还没有任何邻块
  信息的语法元素。
- **风险**：解码端必须逐块写回、且四叉树回溯时必须能回滚。IPC1 的
  `Snap`/`restore()`（`src/ipc1.cpp:903/922`）现在只快照 `nz` 与目标矩形，**新增的
  两个平面也要纳入快照**；否则 RD 试编码会污染上下文。这是本方案唯一的硬性工程点。

### 方案 C（中优先，未实现）：EOB 与幅值尾部的二级上下文

- **AV2 做法**：`lower_levels_ctx_eob()`（`coeff_syntax.c:246`）按 `c` 与
  `height<<bwl` 的 /8、/4 关系把 `coeff_base_eob` 分 4 档；`br_ctx_2d()`
  （`:320`）用 3 抽头幅值和 + `clip=5` 再 `(mag+1)>>1` 钳到 6，色度钳到 3，
  给 `coeff_br` 选上下文。
- **映射到 IPC1**：
  - EOB：`CX_REV_EOB_PREFIX` 现在是 `480 + 10*s + j`（逐位一元码），每尺寸 10 个
    上下文。把"已经写了几个 1"映射到 `lower_levels` 式的 4 档是不必要的；更有效
    的是**把 EOB 的大小与 CBP 邻域类 `g` 交叉**：`cxEob`/`CX_REV_EOB_*` 的索引
    加一个 `g` 维（`3 档 × 10`），增量 20 个上下文。
  - 尾部：`codeMagnitude()`（`src/ipc1.cpp:571`）的频带参数当前是
    `min(5, band)`；可以再加一维"块内已见最大幅值的档"，让大块高能量块与平坦块
    分开建模。
- **为什么排第三**：EOB 与幅值尾部在 bit512 成本分解里分别约 2436 与 4766 理想
  比特，但其中大部分是真实信息量；上下文细化能省的通常是 3%–8% 量级，远小于
  方案 B 对符号位的量级（符号位目前 4291 bit 且完全无上下文分化）。

### 不做：符号的 AV2 式做法

AV2 对色度**所有**系数符号都走裸字面量：AC 符号是 `avm_read_bit()`
（`decodetxb.c:889`），色度 DC（`c==0`，U/V 两个平面）走 `avm_read_literal(r,1)`
（`:880-886`），两种情况都没有 CDF。唯一有上下文的是亮度 DC 的 `dc_sign_cdf`
（`:874-879`）。所以"照抄 AV2"在符号上等于什么都不做——方案 B 的 DC 符号上下文是
**超出 AV2 的自造改进**，这也是它值得先试的原因。

---

## 6. 关键函数与路径索引

| 用途 | 文件 | 函数/符号 |
|---|---|---|
| 系数语法总入口（AV2 侧完整实现） | `svt-av2\...\EntropyCoding\coeff_syntax.c` | `svt_av2_coeff_write_block_transform_ist()`（:669） |
| 色度幅值上下文（LF/HF，3 抽头） | `avm\av2\common\txb_common.h` | `get_nz_mag_lf_chroma()`（:324）、`get_nz_mag_chroma()`（:339） |
| 色度 sig → uvCtx 折叠 | 同上 / `coeff_syntax.c` | `get_nz_map_ctx_from_stats_chroma()`（txb_common.h:472）、`uv_ctx_2d()`（coeff_syntax.c:312） |
| LF 区判定（色度阈值 1） | `coeff_syntax.c` | `lf_limits_2d()`（:240），常量 `SVT_AV2_LF_2D_LIM_UV`（:40） |
| 亮度 sig 的 lf/hf 分段（**不可用**，仅对照） | `coeff_syntax.c` | `lf_ctx_2d()`（:281）、`hf_ctx_2d()`（:292） |
| `coeff_br` 上下文 | `coeff_syntax.c` / `txb_common.h` | `br_ctx_2d()`（:320）/ `get_br_ctx()`（:235） |
| EOB 令牌与分组 | `coeff_syntax.c` | `eob_pos_token()`（:385）、`k_eob_group_start/k_eob_offset_bits`（:379） |
| EOB 处 base 上下文 | `coeff_syntax.c` | `lower_levels_ctx_eob()`（:246） |
| CBP/all_zero 邻域（色度） | `coeff_syntax.c` | `all_zero_ctx_luma()`（:620）、`or_edge()`（:648） |
| DC 符号上下文 | `coeff_syntax.c` | `dc_sign_ctx_of()`（:343） |
| 邻居状态结构与写回 | `coeff_syntax.h` / `coeff_syntax.c` | `SvtAv2CoeffNeighbours`（h:154）、写回（c:1220-1246） |
| 逐条规范论证（色度公式） | `svt-av2\...\docs\coeff-syntax.md` | §2 all_zero、§4 base、§5 br、§6 sign、§9 生命周期 |
| **IPC1 反向系数语法** | `src/ipc1.cpp` | `codeReverseCoeff()`（:592）、`codeLeaf()`（:632） |
| IPC1 上下文基址 | `src/ipc1.cpp` | `CX_*`（:132-161）、`NCTX_REV`（:148） |
| IPC1 邻块占用类 | `src/ipc1.cpp` | `nbrCtx()`（:225）、`nz`（:193） |
| IPC1 幅值/尾部 | `src/ipc1.cpp` | `codeMagnitude()`（:571）、`signedLevel()`（:584） |
| IPC1 符号 | `src/ipc1.cpp` | `cxSign()`（:158）、使用点 :664 与 :623 |
| IPC1 RD 快照（方案 B 必须扩展） | `src/ipc1.cpp` | `Snap::snapshot()`（:903）、`Snap::restore()`（:922） |
| IPC1 语法规范 | `docs/SPEC.zh.md` | §5.2 上下文分区、§5.3 截断码、§5.4 旧语法、§5.5 bit512 |

---

## 7. 结论与优先级

1. 大类基础预测已覆盖；SVT 分数插值、滤波、自适应方向和真实 RD 尚未做逐项对照，不能说已无改进余地。亮度或跨分量依赖按第 2 节排除。
2. **旧系数语法有可测的冗余**，bit512 的同重建配对：`2.286×→1.947×`（4:4:4）、
   `2.216×→1.909×`（4:2:0），全部 155 个可比平面**无一变差**。这是本仓库唯一
   一项"同重建、纯熵编码改动"的确定性收益。
3. **剩余空间按证据排序**：
   1. 方案 B（跨块 level/DC 符号上下文）：唯一还没有邻块信息的语法元素是符号，
      而符号在参考平面上占 payload 约 21%；改动集中、可开关、可回滚，代价是快照
      要扩两个平面。
   2. 方案 C（EOB/尾部二级上下文）：增量上下文 20–40 个，预期 3%–8%。
   3. 方案 A 增量（5 抽头 + `min(5,m)`）：改 3 行，先做以验证"能量模板加宽"是否
      还有收益，可作为 B 的热身。
4. **不要做**：照抄 AV2 的色度符号处理（AV2 自己没有色度符号上下文）；重新捡回
   prevSign（已撤回）；把 DIP/CfL/MHCCP 当作"AV2 有而我没有"的缺口（会引入亮度）。

---

## 8. 证据、哈希与边界

- bit512 实现：`src/ipc1.cpp` 中 `F_REVERSE_COEFF = 512`（:144）、
  `CX_REV_EOB_PREFIX = 480`、`CX_REV_EOB_LOW = 520`、`CX_REV_BASE = 560`、
  `NCTX_REV = 800`；规范 `docs/SPEC.zh.md` §5.5；一致性覆盖
  `tools/conformance.py`（含 `flags=512`、`512|63`、`512|261`、`512|261` q=65535
  各档，见该文件 :80-93）。
- [最新三档配对实测](<../results/experiments/reverse-v1.zh.md>)绑定逐点 JSON 中的 `binary_sha/source_sha`；
  在最终构建上重新运行。只换熵语法，旧点为 `best`（flags 261, qm 4）的归档重放，
  逐点校验 `sha/dec_sha/sse/B` 与归档一致，见[测量脚本](<../tools/paired_coeff.py>)。
- 成本分解：`results/experiments/cost-u444-q24-{261,773}.json`（`IPC1_COST=1`
  的桶级理想比特）。
- 旧语法与 bit512 的上下文区段互不重叠（480..799 vs 0..479），解码端按 flag
  分配 `NCTX` 或 `NCTX_REV`，见 `src/ipc1.cpp:181`。
- **未做/未验证**：方案 B/C 未实现、未测量；第 3 节的 IBP 色度可用性未核实；
  4:2:0 下 4×4 叶的"频带高位恒空"是否代表白付上下文数未单独统计；本文所有
  AV2 结论来自本地源码阅读，未运行 AV2 编码器做消融。
