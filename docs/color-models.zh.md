# 原生色度模型：BT.709 U/V 与 ICtCp Ct/Cp

## 依据与范围

冻结 [IP8Y-v1 规范](<../../IP8-core/SPEC.md>)是单色流，没有感知色彩模型。InkPlane 的现有 [IP5C 容器规范](<../../IPL5-native/SPEC.zh.md#L9>)则保留 `primaries`、`matrix`、`transfer`、`range`；原 [PQ/HLG 测试](<../../IPL5-native/qa.py#L22-L23>)确实写过 `bt2020 / ictcp / pq|hlg / limited`。IP5C 原先保存这些平面的原始码字，不压缩它们。

IPC1 v2 对已处在该模型中的 **单一 Ct 或 Cp 平面**做原生整数帧内压缩。也可以编码带标识的 BT.709 U/V；v1 原有无标识入口和码流保留。v2 的 4 个额外字节区分矩阵、传递曲线、分量、范围，并与其余头部和负载一起校验。v3 的 `enc-v3-tagged` 沿用这四个字段，在同一分量码字上另可使用局部重采样和剪切。详见[码流规范](<SPEC.zh.md>)。

**编码输入与解码输出均为该分量本身的无符号存储码字**，不是转回 RGB 或 BT.709。编码、解码及预测不读 I/Y、另一个色度面、ICC、LUT 或其他文件。本功能不是 HDR 色彩管理或渲染器，也不声称将一对 Ct/Cp 无需 I 即转换为同一原图的 U/V。范围标识声明输入语义，不对数值进行全/限幅转换。若输入为 RGB，需要调用者先完成正确的上游颜色变换。

## 命令

```powershell
# 这里的 69×91、10-bit 为色度平面自身的尺寸，不是画幅尺寸。
src/ipc1.exe enc-tagged 69 91 10 25 773 4 ictcp ct pq limited ct.raw ct.ipc1 ct-enc.raw
src/ipc1.exe info ct.ipc1
src/ipc1.exe dec ct.ipc1 ct-dec.raw

# 从已有 IP5C raw (mode 0) 分离、压缩两个色度面。忽略 Y 内容，只用维度定位分量。
python tools/ip5c_chroma.py ../IPL5-native/qa/pq.ipl out-pq --q 25
# v3，单独输出原生 Ct/Cp（可传 --exe 选择构建）：
python tools/ip5c_chroma.py ../IPL5-native/qa/pq.ipl out-pq-v3 --q 25 --rail-tools 3
```

[IP5C 导入工具](<../tools/ip5c_chroma.py>)支持 4:4:4、4:2:2 和 4:2:0 的奇数尺寸，不做重采样；不处理 opaque 或混合层的 IP5C，也不迁移完整画面元数据。解码由 [C++ 编解码器](<../src/ipc1.cpp>)独立完成。

## 验证与未测项

[标识测试](<../tools/tagged_conformance.py>)覆盖合成 U/V、Ct/Cp 和已有 [PQ](<../../IPL5-native/qa/pq.ipl>)、[HLG](<../../IPL5-native/qa/hlg.ipl>) 两个 IP5C QA 文件实际分离的四个色度面。对每个平面验证：两次编码确定性、只给码流的新进程逐字节回读、v1/v2 同设置算术负载完全相同、合法标识读取、无效标识/CRC 拒绝。[测试证据](<../results/experiments/tagged-v2.json>)记录完整字节与 SHA。

[v3 证据](<../results/experiments/rail-tagged-ip5c.json>)对同一四个真实分量分别测 `tools=1/3`，核查标签、CRC、尺寸、35 计数，并让独立解码进程只读取单平面码流。导入工具的 `--rail-tools` 接受 [v3 的所有工具组合](<SPEC.zh.md#212-v3-可扩展工具字节>)，不传选项仍是原 v2。使用新构建的[远端延展兼容回归](<../results/experiments/extension-compat.json>)用外层 CRC 正确但 Y 码字不同的 IP5C，确认两个原生传递曲线的 Ct/Cp 在 36 组回读中不受 Y 影响。采用 `--rail-wide-slope --rail-tx-search` 的[独立回读](<../results/experiments/joint-compat.json>)也通过冻结解码器；`--decoder` 可显式选择回读构建。用 `--rail-tools 47 --step-mode 2` 可对原生码字试抗锯齿台阶和窄带；[12 次真实 IP5C 分量回读](<../results/experiments/step-compat.json>)覆盖三个选项，验证编码前改变 Y 时每份流仍逐字节相同。`--rail-tools 111` 启用步带邻居信令，`--step-carry` 另提议同分量邻居形状。[真实 PQ/HLG 原生验证](<../results/experiments/step-model-compat.json>)覆盖两档和远端延展组合，修改 Y 均保持结果。无须转回传统 U/V。

这些 PQ/HLG 文件是容器验证用码字，不是 HDR 自然素材。它们验证压缩和回读路径，不证明视觉增益或 ≤1.2×。40 dB AOM P4 主对照仍只用冻结 BT.709 语料；ICtCp 若另建对照，需同位深、同转移函数、同分量真值，单独报告。

历史 [Python 脚本](<../tools/color_models.py>)试验了 SDR 立方根近似和 OKLab；没有逆函数，也不是 IP5C 模型。实测核对还发现 Q16 OKLab 样本与浮点归一化常数单位混用、Ct 量程截断及 `reshape` 没按空间切 8×8 块。因此旧 [AC 探针](<../results/color-models.json>)和[第二批探针](<../results/color-models-2.json>)保留为历史，不据此判断哪种模型更省或等视觉质量。
