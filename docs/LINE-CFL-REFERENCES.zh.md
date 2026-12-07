# InkPlane 的线条预测、重建亮度 CfL 与码率

当前 FFmpeg 有损预设要试验 CfL，编码和解码都要**先重建所需的 Y，再预测 U/V**。现有编码器把亮度切片、整面 U、整面 V 分作独立任务，每个 `Pic` 只接收本分量的像素。解码器同样独立重建各任务，P1/P2 的 ICR1 校正在整图拼好后执行。若以可识别的新语法约定使用内层 IC3S 解出的 Y，就可以在整图校正前重建色度。历史 I12C 先解 U/V，再用两者辅助 E12 亮度。[FFmpeg 有损入口](../tools/new20_d3d/ffmpeg/inkplane.c#L147) · [各分量编码与拼包](../tools/new20_d3d/encode.inc#L95) · [冻结源码中的 ink_speed.cpp::decodeFrame，第 140–163 行](../results/line-cfl-4k/base-source.zip) · [历史 I12C 的 dec](../../IPL12-speed/release/color12.py#L21)

## 上游如何预测线条与色边

**方向预测从已经重建的边界延伸纹理。** 实验 SVT-AV2 M6.11 的 `svt_av2_intra_directional_predict_tools` 在小于 90° 的区域把块内位置 `(x,y)` 投影到上边的 `t=64x+(y+1)dx`，大于 180° 时对左边做对称处理。在 90° 与 180° 之间，向上投影越过左上角时改读左边。色度对相邻两个参考样本按 32 个相位线性加权，亮度使用四抽头相位滤波后裁剪。官方 AVM v1.0.0 的 `av2_highbd_dr_prediction_z2_c` 与 `highbd_dr_predictor_idif` 有对应实现。多参考行选择（MRLS）中的“行”指距当前块不同距离的已重建参考行或列。[SVT-AV2 边界与投影](https://github.com/user-Wing/av2/blob/10b89d4f6b24487c5140cc9a4a27cf9386e4894a/Source/Lib/Prediction/intra_prediction.c#L512-L649) · [AVM 过角投影](https://github.com/AOMediaCodec/avm/blob/966a7d7cd6fcf60360caf5dc413b2aeeb65e144d/av2/common/reconintra.c#L565-L603) · [AVM 分量与参考行选择](https://github.com/AOMediaCodec/avm/blob/966a7d7cd6fcf60360caf5dc413b2aeeb65e144d/av2/common/reconintra.c#L1315-L1350)

InkPlane 已有两种可对照的线条工具。`Pic::railValue` 以八分之一像素坐标 `8u−s(v+1)` 从重建边界取样，也支持过角。`Pic::stepWeight` 以 `8v−a−su` 确定两色台阶的覆盖率，窄带由两个相隔 `span` 的台阶相减得到。`stepParameters` 要为几何和颜色残差写码，`stepAnchors` 从本分量上边和左边的重建值估计两侧颜色。线条跨越整块时，可直接检验这部分参数开销能换回多少变换残差位。[rail 投影与插值](../src/rail.inc#L40) · [STEP 几何与因果锚点](../src/step.inc#L13) · [STEP 参数语法](../src/step.inc#L75)

**CfL 用重建亮度解释色度相对局部 DC 的变化。** 实验 SVT-AV2 的 `intra_cfl_predict` 在其 4:2:0 盒式下采样分支使用下式。`L₈` 是以八倍码值表示的当前亮度，`L̄₈` 与 `DC_C` 分别取自可用的上、左重建亮度和当前色度的邻接样本。U、V 各用自己的斜率。[SVT-AV2 下采样、邻域与重建](https://github.com/user-Wing/av2/blob/10b89d4f6b24487c5140cc9a4a27cf9386e4894a/Source/Lib/Prediction/intra_prediction.c#L718-L809) · [AV2 规范 §7.13.5](https://av2.aomedia.org/v1.0.0/20260528_38f28e7_AV2_Spec_v1.0.0.pdf#page=508)

```text
L₈(x,y) = 2 × (Yrec[2x,2y] + Yrec[2x+1,2y] + Yrec[2x,2y+1] + Yrec[2x+1,2y+1])
Cpred(x,y) = clip(DC_C + roundSigned(α_Q8 × (L₈(x,y) − L̄₈) / 2048))
```

显式模式把信令中的 Q3 斜率乘 32 得到 `α_Q8`。隐式模式用邻边配对样本求斜率，近似为 `256 × cov(L,C)/var(L)`，定点除法、限幅与零分母有确定规则。AVM 的 `av2_cfl_store_block` 从亮度重建缓冲取值，`cfl_compute_parameters_alt` 减去邻域亮度 DC，`av2_cfl_predict_block` 选择显式或派生斜率。AVM 还支持其他 4:2:0 下采样滤波器。InkPlane 可检验亮度和色度边缘重合时，预测能省多少 U/V 残差。等亮度的彩色边缘仍需要色度自身的预测和残差。[SVT-AV2 定点斜率](https://github.com/user-Wing/av2/blob/10b89d4f6b24487c5140cc9a4a27cf9386e4894a/Source/Lib/Prediction/intra_prediction.c#L691-L708) · [AVM 取重建 Y 和滤波器选择](https://github.com/AOMediaCodec/avm/blob/966a7d7cd6fcf60360caf5dc413b2aeeb65e144d/av2/common/cfl.c#L798-L874) · [AVM 减邻域 DC](https://github.com/AOMediaCodec/avm/blob/966a7d7cd6fcf60360caf5dc413b2aeeb65e144d/av2/common/cfl.c#L184-L218) · [AVM 选择斜率](https://github.com/AOMediaCodec/avm/blob/966a7d7cd6fcf60360caf5dc413b2aeeb65e144d/av2/common/cfl.c#L606-L641)

## 如何判定省下了位数

在启用算术编码前缀试算的路径上，SVT-AV2 的 `local_basic_cost` 先重建候选，再用同一前缀试写。`svt_av2_rd_cost` 计算 `D + round(λ_Q8 × R_Q12 / 2²⁰)`。`refine_cfl_pair_rd` 把 U/V 联合符号、斜率索引与实际量化系数一起试写，并回放赢家核对率和代价。AVM 的 `av2_rd_pick_intra_sbuv_mode` 同样把模式选择、适用的斜率或索引费加到残差率上，再调用 `RDCOST`。派生斜率能省显式参数，调用该模式仍可能需要选择位。[SVT-AV2 定点率失真代价](https://github.com/user-Wing/av2/blob/10b89d4f6b24487c5140cc9a4a27cf9386e4894a/Source/Lib/Encoder/rd_frame.c#L136-L152) · [SVT-AV2 同前缀试算](https://github.com/user-Wing/av2/blob/10b89d4f6b24487c5140cc9a4a27cf9386e4894a/Source/Lib/Encoder/rd_frame.c#L1904-L1932) · [SVT-AV2 联合试写与回放](https://github.com/user-Wing/av2/blob/10b89d4f6b24487c5140cc9a4a27cf9386e4894a/Source/Lib/Encoder/rd_frame.c#L2784-L2817) · [AVM 色度模式开销](https://github.com/AOMediaCodec/avm/blob/966a7d7cd6fcf60360caf5dc413b2aeeb65e144d/av2/encoder/intra_mode_search.c#L701-L761)

InkPlane 可沿用 `Pic::rdObjective` 的 `可见重建 SSE + q² × (48/256) × ΔrdBits` 做块内比较。比较时恢复同一算术与重建状态，同时计入新模式的开关、几何或斜率，以及量化残差。`AC::rdBits` 由当前算术区间、已输出和待输出的位数推得。整图检验还要计入终止、字节对齐、头和 CRC，以独立解码后的同质量整包字节衡量收益。[冻结实现中的 ipc1.cpp，第 170、371、1779 行](../results/line-cfl-4k/base-source.zip) · [实际编码 λ](../tools/new20_d3d/encode.inc#L98) · [IC3S 头与分量载荷](../tools/new20_benchmark/ink_speed.cpp#L78)
