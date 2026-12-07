# IPC1-chroma：实现与验证状态

**独立色度基线已交付，冻结 40 dB 全量主判据达标。** 两种格式分别达到 1.19400× / 1.06773×；单列的 4:4:4 留出没有达线。未改动 InkPlane 的旧项目、冻结语料或 AOM 点。

## 实际交付

- [C++17 编解码器](<../src/ipc1.cpp>)和[码流规范](<SPEC.zh.md>)：单色度平面、8/10/12/14/16 位、整数预测和解码。基础/方向/仿射预测、四叉树、DCT-II/DST-VII/恒等变换、频率量化矩阵和可选后滤波。
- **bit1024 局部共享线**移植 [IP8Y-v1](<../../IP8-core/SPEC.md#L7-L13>)的 64×16 条带坐标、两个 4 位端点、两个原生色度值和逐叶选择；IPC1 自己的语法和残差不与 IP8Y 位兼容。竞争分支按真实 RD 付几何头成本；旧 bit16 的全幅列登记不改。`BOUND` 保留对应的有限边界掩膜。[独立写入的几何向量与编码回归](<../results/experiments/local-line-conformance.json>)包括实际命中。
- **bit512 反向系数编码**：参考 SVT-AV2 色度的因果三点幅值模板。实现分组 EOB、EOB 非零省位、反向扫描与 `0/1/2/3+` 量级决策。维持原向前语法给旧码流，未宣称 AV2 位兼容。
- **bit4096 矩形**：方节点可按 H/V 分成两个 2:1 终止叶，分别做单分量 DC 和分离 DCT-II。矩形与两类线互斥，允许与近邻组合；不需要从亮度借分块或残差。[矩形规范](<SPEC.zh.md#46-矩形终止叶bit4096>)。
- **bit8192/16384 方向模板**：方叶和矩形叶只从当前色度的两层已重建边界推导一个两抽头方向。选位分支按真实率失真在旧预测和该方向间选择，通过验证；纯自动分支量化结果显著变差，不作为推荐配置。[模板规范](<SPEC.zh.md#47-纯同分量因果方向模板bit8192bit16384>)。
- **BT.709 U/V 与 ICtCp Ct/Cp**：保留 v1 无标识语法；v2 新增 BT.709 和与既有 IP5C 对应的 BT.2020/ICtCp PQ、HLG，并在同一原生分量上真正经过压缩与独立解码。见[色彩模型说明](<color-models.zh.md>)及[旧容器导入](<../tools/ip5c_chroma.py>)。不实现亮度推导色度、不在解码做 RGB/HDR 显示转换。

- **最新 IP10C 亮度路线已接入两项独立实验**：[像素残差](<SPEC.zh.md#48-同分量自适应像素残差bit32768>)在 8/16 长边的可见叶内实现 MED/梯度/滚动、在线偏差和有界 Rice，不读亮度；[SVT 式小块变换搜索](<SPEC.zh.md#49-编码端小方块变换搜索码流不变>)使用旧语法比较预测×DCT-II/DST-VII/恒等。可单开或合用，现保留为候选。

- **IP10C 局部边界与残差剪切**：[v3](<SPEC.zh.md#410-局部边界重采样与可选残差剪切v3>)对可见方／矩形按幅差启用上／左边，按真实 RD 试写四抽头 Q3 重采样和可选剪切；只置换残差、不改源平面。`tools=1/3` 分测两项，旧语法不变。

- **过角、邻居复用和扩展斜率搜索**：在同一分量的重建上作对边续接，或复用已提交邻居的方向组。保留 v3 `1/3`，新增 `7/11/15`；编码端可额外试去 DC 的 SATD 斜率。详见 [v3 规范](<SPEC.zh.md#410-局部边界重采样与可选残差剪切v3>)。

## 当前成绩

**推荐 `v3/tools=111`、`31493/qm2`＋真实 RD＋额外斜率＋双色步带模式 2（不加延续候选）。** [40 dB 全量](<../results/experiments/step-neighbor-model-all-40dB.json>)对 AOM P4 的几何均值为 **1.19400×（4:4:4，74/96）**、**1.06773×（4:2:0，83/96）**；合计 **1.14852× / 1.07870×**。比 [tools=15](<../results/experiments/corner-full-all-40dB.json>)同覆盖省 **1.42% / 3.44%**；不可比的 22/13 个平面仍为锚点未夹住。单列的 40 dB 留出为 **1.23437×（26/32）**、**1.11493×（29/32）**。主判据按全量几何而非合计，不能解读为所有平面或其他素材都过线。[三档明细与复算](<../results/experiments/step-model.zh.md>)。

[前版 `tools=3` 全量](<../results/experiments/rail-shear-all-40dB.json#L89-L229>)几何比 1.23159× / 1.12034×；上一推荐 `tools=15` 在相同覆盖再省 **1.65% / 1.30%**。单独修改邻居熵模型的[同重建对照](<../results/experiments/corner-recode-40dB.json>)反而增 0.157% / 0.195%；这里只确认三个改动合在真实 RD 中的净增益，不归因给任何单项。

[三档全量实测](<../results/experiments/rail.zh.md#L42-L67>)回读 1,161 个质量实点，37/40/43 dB 各保持旧锚的可比覆盖。版本对照：40 dB 验证集只付新头与选择位，几何比增 0.73% / 0.57%；[局部重采样](<../results/experiments/rail-pred-val-40dB.json>)降 7.04% / 9.21%，[加可选剪切](<../results/experiments/rail-shear-val-40dB.json>)降 7.07% / 9.18%，全部保持 16/16 覆盖。按预定的较差格式最小化规则锁定 `tools=3`；收益主体是局部预测路径，不能把两者之间不足 0.04% 的差异当成稳定剪切收益。

[IP10C 与 SVT 式对照](<../results/experiments/ip10-svt.zh.md#L24-L39>)在 40 dB 验证集每种格式各 16 个可比平面。两项合用对 P4 为 1.223×/1.199×，相对 `31493/qm2` 是 **+0.23%/−0.38%**。两种单开和组合都未在两格式同步变好；这轮旧语法内的两项仍可分别开启，不纳入 v3 新推荐。

[方向模板对照](<../results/experiments/template.zh.md>)：对 `6917/qm2`，同一验证集强制旧预测但发送选择位的版本略增 0.44%/0.54%，自动采用增加 88.86%/28.08%，真实 RD 选位版则省 4.06%/5.66%。全量 40 dB，选位版分别省 5.55%/5.92%。

[矩形消融](<../results/experiments/rect.zh.md>)在验证集分别省 5.23%/5.93%（对 `773/qm2`），全量 40 dB 省 3.76%/4.91%。与近邻叠加后对 `2821/qm2` 又省 3.41%/4.36%。两条对照各自夹点，不把同 Q 数据当等质。

[近邻消融](<../results/experiments/near.zh.md>)对比冻结 `773/qm2`：同重建时 40 dB 完整字节变化 +0.13%/−0.13%，重新做 RD 后几何比分别下降 1.86%/1.60%。[局部几何／量化矩阵等质报告](<../results/experiments/local-line.zh.md>)保留早期 1.520×/1.388× 的 qm2 对照及夹点。

独立的 bit1024 消融仍用 qm4：真实图中有 LINE 叶命中，但 40 dB 为 1.526× 和 1.423×，相对 qm4 对照约 −0.14% 和 +0.11%，故不作默认推荐。[真实 RD 初始报告](<../results/experiments/true-rd.zh.md>)保留 qm4 的 1.529× 和 1.422× 与分块/RDOQ 分项，是当前增量试验的直接对照。

下面的[三档同重建配对报告](<../results/experiments/reverse-v1.zh.md>)从逐点数据生成，分别列 37/40/43 dB 的几何平均、完整字节合计、样本数、各 U/V 合计。仅在双方有整数实点夹住质量时内插；没有用不匹配平面填洞。40 dB 的分母仍是每种几何的 96 个平面；不可匹配的原因在逐点 JSON 中。

配对将旧编码器的流 SHA、重建 SHA、SSE、尺寸回放到与归档完全相同，再切换 bit512。新旧两个独立解码进程都校验编码端重建；每个匹配点的新旧重建逐字节相同。这一步隔离了熵编码收益，未把 PSNR 变化、选择新语料或换锚点算进提升。[旧结果](<../results/summary.md>)保留作对照。

[冻结语料 manifest](<../corpus/manifest.json>)有 48 张原图、逐分量网格和 SHA；[AOM 协议与二进制 SHA](<../results/anchors/protocol.json>)不变。[锚点抽查](<../results/experiments/anchor-replay.json>)核对所有锚点记录的原始分量哈希与尺寸，并复现两个不同几何/CRF 的 AOM 码流、重建和字节。没有把两个锚点的实编验证说成全量重编。

## 验证范围

- [双色步带邻居模型](<../results/experiments/step-model.zh.md>)按冻结验证只选中“邻居信令、不另加延续候选”。[89 个同重建点](<../results/experiments/step-model-pair.json>)完整字节略增，不能把重新 RD 的收益归给静态省位；原流逐字节可逆，非几何桶不变。另有[独立写流](<../results/experiments/step-model-conformance.json>)检验顶/左冲突、邻居跨尺寸、色级端点和非法语法；[兼容性](<../results/experiments/step-model-compat.json>)确认原 `tools=47` 的 89 个点完全复现、实际 PQ/HLG Ct/Cp 共 12 次回读不受 Y 改变。

- [IP10C 双色台阶和窄带](<../results/experiments/step.zh.md>)加到单色度 v3 `tools & 32`，保留残差与旧回退；完整等质几何在验证上省 0.3563%／3.2593%，4:4:4 未过 0.50%，没有开留出。[独立向量](<../results/experiments/step-conformance.json>)覆盖全部八工具值、8/10/16 位、两轴、方/矩、裁剪、窄带和 16 位颜色级端点；[兼容与 IP5C](<../results/experiments/step-compat.json>)逐字节重放 264 个旧质量点，真实 Ct/Cp PQ/HLG 的 12 组独立回读中，改变输入 Y 不改变色度流（其中实际提交了新形状）。

- [方向×剪切×变换](<../results/experiments/joint.zh.md>)为纯编码选配，不加码点；四个验证候选均没有通过预定门槛。新旧解码器逐像素回读 [手写的 8/10/16 位 DST-VII/IDT 方向叶](<../results/experiments/joint-conformance.json>)；关闭新搜索精确复现 264 个训练/验证旧点，开启时 8 个原生 Ct/Cp [HDR 组合](<../results/experiments/joint-compat.json>)在改变输入 Y 后码流不变。

- [已提交方向远端边](<../results/experiments/extension-conformance.json>)覆盖 8/10/16 位、双轴、纯第四抽头、可见裁剪及跨 32/64；四个新工具值与前代兼容边界已验证。[验证实测](<../results/experiments/extension.zh.md>)显示 `31/qm2` 只省 0.4745% / 0.5526%，未过事先锁定的 4:4:4 门槛。保持 `15/qm2`；四个新工具值仅选配。[兼容与原生回读](<../results/experiments/extension-compat.json>)复现 395 个 `15/qm2` 旧实点，36 组 PQ/HLG 原生分量在替换 Y 后保持相同码流。

- [过角与邻居组独立向量](<../results/experiments/corner-conformance.json>)覆盖 8/10/16 位、双轴/方矩/剪切、复用各上下文和非规范编码；两个熵重编码工具顺序可交换。[兼容与原生导入](<../results/experiments/corner-compat.json>)验证 `tools=3` 的 455 个冻结质量点码流、重建和计数不变，20 组 v2/v3 PQ/HLG 分量仅有码流独立回读，替换原输入 Y 不改变色度流。
- [v3 独立回归](<../results/experiments/rail-conformance.json>)：4 个独立写流/重建向量、8/10/16 位、双轴九斜率、方矩的正负剪切、近邻逐字节反转和 10 个非法头用例。[旧 419 点](<../results/experiments/rail-old-replay.json>)逐字节复现；[8 个既有 PQ/HLG 分量×工具组合](<../results/experiments/rail-tagged-ip5c.json>)新进程回读并核对 35 项提交计数。

- [IP10C / SVT 对照回归](<../results/experiments/adaptive-conformance.json>)：3 个独立 Rice 码流，8/10/16 位、双轴、三种预测、方和矩形、最大合法级及逃逸；冻结解码器可读取只用 TX 搜索的旧语法流。[419 个冻结模板实点](<../results/experiments/ip10-svt-old-replay.json>)关闭新工具后逐字节复现；[BT.709/ICtCp PQ/HLG](<../results/experiments/ip10-svt-tagged-v2.json>)单分量回读通过。
- [模板回归](<../results/experiments/template-conformance.json>)：五个独立码流向量、七组编解码夹具，覆盖 8–16 位和全部七个可达选择上下文；PQ/HLG 近邻重熵编码可逆。[原生标记回读](<../results/experiments/template-tagged-v2.json>)与关闭模板时[791 个旧实点逐字节复现](<../results/experiments/template-old-replay.json>)均通过。
- [矩形回归](<../results/experiments/rect-conformance.json>)：六个独立向量、八组编解码夹具，满 EOB、六种矩形及所有位深；新编解码提交树统计一致，[原生标签](<../results/experiments/rect-tagged-v2.json>)独立回读。关闭矩形时方块与旧局部线共 1,196 个 40 dB 实点逐字节不变。
- [近邻回归](<../results/experiments/near-conformance.json>)：独立非零量化级向量、非法依赖、v1/v2、与几何组合；三档共 816 个可逆同重建端点及 964 个真实 RD 读回实点。新构建在 bit2048 关闭时[逐字节复现 323 个局部线实点](<../results/experiments/near-local-line-regression.json>)，[带两个新旗标的原生 PQ/HLG](<../results/experiments/near-tagged-v2.json>)亦通过独立解码。
- [最终局部线回归](<../results/experiments/geom-conformance.json>)：4 个独立写入向量、6 组编解码夹具、正常样本复现并修复跨试写分支的 PLANAR 缓存污染；最终构建逐字节重现 590 个旧 RD、323 个局部线、505 个 qm2 实点，并交叉解码归档。两个原生传递函数在[最终标记验证](<../results/experiments/geom-tagged-v2.json>)均通过独立回读。
- [真实 RD 交叉回读](<../results/experiments/true-rd-conformance.json>)：4 种编码端配置、36 组测试；使用新旧两个解码器，检查确定性及提交的分裂/模式计数。关闭两个试验开关时，[310 个冻结 40 dB 对照实点](<../results/experiments/true-rd-option-off.json>)的码流、重建和 SSE 保持完全一致。
- [回读测试](<../tools/conformance.py>)：独立进程重建一致、两次编码确定性、所有位深、极值 Q、奇数尺寸/1×1/长条形、常数/棋盘/噪声、几何实际命中、带/不带 RD、合法旧流及常见畸形输入拒绝。
- [v2 验证](<../results/experiments/tagged-v2.json>)：v1/v2 同设置负载相同，四个合成原生分量和从既有 PQ/HLG QA 容器分离的四个原生分量均可仅有码流回读；CRC/非法标识拒绝。没有把 ICtCp 样例并入 8-bit U/V 的 P4 比率。
- [实验脚本](<../tools/paired_coeff.py>)逐点存完整计费、两个进程耗时、SSE、码流/重建 SHA；仓库中旧点没有被覆盖。历史试验结果、现有能力和目标差距分开记录。

## 下一步

主指标达到；如继续改进，优先降低 [4:4:4 在留出素材上的差距](<GAP.zh.md>)。不因聚合达标换锚，也不使用已开启的留出点来挑选新配置。
