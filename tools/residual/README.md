# 高纹理残差研究基线

从 integration 上的 `cb448c3` 和高纹理分支 `c37be78` 接入。原生命令行 i1 与这里的 R8 研究包使用不同封装。后者依赖本机的旧解码器，不能交给正式图片 CLI。

## V1 长尾复算

使用下文的 Python 和工作区布局，在仓库根目录用 `python -B tools/residual/run93.py` 后接以下阶段，按顺序运行。先完成 `entropy_build.py hundred` 和小波构建。单卡上串行执行神经阶段。未配置高纹理工具时原生 i1 仍能编码，复现研究数字需要相同工具和历史归档。

1. `inventory` 固定旧名单并校验同图 P4 与旧包，`fresh lines` 和 `full` 按顺序测试传统分支，`fresh n17` 补纯神经夹点。
2. `texture` 在五个纹理样本上对比相位预测与小波。小波码流及依赖优先取本树 build，缺失时读相邻 InkPlane-Residual 的产物。
3. `candidates` 可预热熵编码。默认写入 rd23/merge93/entropy，环境变量 `IPL93_SCRATCH` 可指定空缓存目录。改动熵模型后请使用新目录。
4. `report` 逐图选择并复原入选包。先取最近夹点，随后执行 `refine` 并再执行一次 `report`。首次补测把原表存入 nearest。对同分合格但高侧未过的传统、纯神经和亮色分路配方，试更接近参考分数的高侧实包。`.matched` 仍要满足两项画质检查，并且高侧实包比对照小。
5. `verify` 不依赖熵缓存独立计费，`decode` 复解换路和重点图，`page` 生成离线页面。产物在工作区 Lab/Reports/ipl-integration-1224。新数据在原生 V1 91–95 内插到 93，每对端点同图同配方，选择标记按每包 1 B 计。
6. 旧 N95 像素缓存缺失时，工作区的 `read95.py` 从保留的神经码流或四版包复原，再核对原始摘要。历史复算可能需要重新生成旧候选。

[本机实测与失败点](../../build/residual/实测.md) · [千图结果](../../build/residual/causal1000.csv) · [严格版](../../build/residual/protected999.csv) · [五图实包](../../build/residual/route93/summary.json)。以上文件在复跑或本机归档中查看，数据和二进制不进 Git。

## 复跑前提

- 使用本机 Windows x64、VS 18、Windows SDK、Python 3.12、NumPy、OpenCV。FFmpeg 需匹配 `Lab/Native4K/manifest.json`，可用 `IPL_FFMPEG` 指定。
- 保持相邻 `Shared`、`Lab`、`InkPlane-Merge/build/image-env` 目录。输入包括 `Lab/Archive/ipl-1223/IPL-causal23-1740`、`Lab/Reports/p2-r8-1220`、相邻的训练环境、历史模型、已复解底图与 P4 实包。缺任一历史依赖时先恢复缓存。冷解 IGS1 使用历史神经后端。
- 从本工作树根目录的 x64 VS 开发者命令提示符运行。保留 Python 断言，不要用 `-O`。固定输出在 `build/residual`，同一目录一次只跑一套同名实验。

```bat
set PYTHONUTF8=1
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
call uhd\build.cmd
if not exist build\residual mkdir build\residual
pushd build\residual
cl /nologo /std:c++17 /O2 /LD /EHsc /MT ..\..\tools\residual\range.cpp /Fe:range.dll
popd
python -B tools/residual/ledger.py
python -B tools/residual/bench.py
python -B tools/residual/entropy_build.py
python -B tools/residual/entropy.py
python -B tools/residual/entropy_bulk.py causal1000 2
python -B tools/residual/entropy_bulk.py protected999 2
python -B tools/residual/entropy_bulk.py verify causal1000
python -B tools/residual/entropy_bulk.py verify protected999
python -B tools/residual/dual.py
python -B tools/residual/sparse.py
python -B tools/residual/verify95.py
```

`ledger.py` 对照 P4 和历史包，核对散列并拆分残差。两份全量清单的人群不同，不能相加或混用分母。双 95 指历史冻结分及原生 V1 均至少 95。全量比值按实包总字节相除，和网页的 V1 93 插值分开。

`entropy_build.py` 在构建目录复制并修改冻结版熵编码代码。模型 1 用原 ColorMix，模型 2 加频带、方向、非零密度和因果邻域，模型 3 再加底图变换系数。全量只用模型 2，码流首字节为 0 时直接取原包，为 2 时由尾段长度及 CRC 定位并逆转。长度字段无法原样还原、定位歧义或不省字节就回退。所有包都付 1 B。批处理校验已完成行后续跑，改变实现时使用新的空输出目录。单包恢复示例为 `python -B tools/residual/entropy_bulk.py restore build/residual/entropy/causal1000-2/H3.pkt build/residual/restored.bin`。

`dual.py` 测 H3 的双 95 滤波候选。`sparse.py` 在较低码率的 IGS1 上增加稀疏低频修正，SPR1 头记录重建步长和流长，后接修正流及可逆内包。`verify95.py` 从新包冷解，重算双分及局部误差，逐项对照两份旧包，再按实付字节选路。最终 CSV 路径相对 `build/residual`。两份 CSV 复用相同实包，不覆盖历史文件。

## 前百残差与全量双 95

在上面首轮命令完成后执行。两套上轮实包各按残差字节降序取 100 张，使用并集做实验。30% 压力测试按千图账本逐张定预算，整包最多为上轮包长减去旧残差的 30%。补码到原包预算的第三层单列。严格账本独立选包，不套用千图的分母。

```bat
python -B tools/residual/hundred.py
python -B tools/residual/entropy_build.py hundred
python -B tools/residual/models.py
python -B tools/residual/primary.py
python -B tools/residual/primary.py far
python -B tools/residual/near.py
python -B tools/residual/prepare.py far primary
python -B tools/residual/prepare.py near
python -B tools/residual/cascade.py far primary
python -B tools/residual/rescue.py bridge
python -B tools/residual/rescue.py near
python -B tools/residual/focus.py
python -B tools/residual/allocation.py
python -B tools/residual/trim.py
python -B tools/residual/finish.py prove
python -B tools/residual/finish.py verify
python -B tools/residual/finish.py report
python -B tools/residual/summary.py
```

- GPU 任务按顺序跑。遇到 R8 队列超时，释放本实验的失败进程后重跑相同命令，保留已经核实的结果。可在 `prepare.py near` 前运行 `prepare.py cached`，仅接受与历史实包解码哈希一致的重建，剩余由 `near` 冷解。修改算法或输入后换用新的输出目录，避免复用旧结果。
- 模型 4 在同平面分块之间沿用概率统计。模型 5 再加入方向邻域、扫描位置、连续零及符号。模型 6 降低学习率。接收器从 1 B 标志复原 ICRJ 尾段。串行概率依赖有并行度成本。
- `primary.py` 用 N95 和更粗的 P2，色度增益为 38/32。第二档按首档的实包长度调整。主体带 114 B 滤波系数。`near.py` 另选接近门槛的低点，`bridge` 复用严格账本的低价主体。
- MSR1 的 10 B 头包含主体类别、预测参数长度及内包长度。0 或 24 B 色度预测参数后接任意个 7 B 层头和各自的区间码流。每层标明频带、定点步长及流长。首层补 8×8 低频，第二层补中频，第三层按已重建误差再量化。色度按需补码，区域加权只影响编码端选系数。接收器使用 `levels.decode`，不读原图、帧号或参考分数。
- 两项分数均须达到 95，且相对各自上轮最多下降 0.25。亮度、U、V、外围误差最多恶化 0.1 dB，线条、高光、暗部、接缝和块误差 P99 最多 0.5 dB，CAMBI 最多增加 0.03。先核对复原字节或整包冷解，再用各自原图和门槛逐行校验。
- [本机结果](../../build/residual/hundred/实测.md)与[交互页](../../build/residual/hundred/review.html)单独归档。复跑的可机读结果在 `build/residual/hundred/*-final.csv`、`*-summary.json`、`stress.csv` 和 `allocation.csv`，最终路径相对于 `build/residual`。本轮含对既有图片的逐图搜索，不能代表新语料或视频。
- 从最终 CSV 的 `path` 取文件，执行 `python -B tools/residual/finish.py extract archive <packet> <new.yuv>` 可从实包复解并打印像素 SHA。严格账本将 `archive` 换为 `protected`，输出为 3840×2160 全范围 10 位 4:2:0。

## 五图消融

```bat
python -B tools/residual/transform.py
python -B tools/residual/trial.py
python -B tools/residual/condition.py
python -B tools/residual/route93.py
python -m pip install --target build/residual/wavelet/deps --no-deps PyWavelets==1.10.0
pushd build\residual\wavelet
cl /nologo /O2 /MT /EHsc /LD ../../../tools/residual/wavelet.cpp
popd
python -B tools/residual/wavelet.py
python -B tools/residual/wavelet_pair.py
```

- `bench.py` 对齐 `av2intra93/compare.csv` 的实包，N95 底图仅 H8 改 N120，P2 使用 CPU 和 IC93 对应的无 R5 路径。核对归档像素及原生评分。五图使用按神经包摘要索引的已解底图。
- `transform.py` 用其他作品的 48 张 fit 图学习 Q14 基。TRX1 对照 DCT/KLT 的 8 和 16 块，整图共享变换表单列。训练清单见 `transform/fit.txt`。`trial.py` 输出真实 YUV 包，按 V1 搜步长，不外推缺失夹点。
- `condition.py` 传 240 B 定点滤波系数，按亮度 2×2 相位估计校正，色度使用已解亮度和另一色度。`route93.py` 比较同一条件熵模型下的原包与合格校正包，实际复解、计入滤波和熵编码各 1 B 选择器。
- `wavelet_pair.py` 用 sym8 小波包和亮度预测色度，计入矩阵费用。子命令 `report` 从 12 个候选复解并核对像素，复用已测评分。色度、外圈和 Y 允许最多退化 0.10 dB，线条、亮点、暗部、接缝和块 P99 各 0.50 dB，CAMBI 增幅上限 0.03。

## 论文到实验的对应关系

[主变换和二次变换联合优化](https://arxiv.org/abs/2505.15104) 提供共享变换对照的出发点，当前只测试完整 KLT，尚未实现联合率失真训练。[条件残差编码](https://arxiv.org/abs/2307.12864) 与 [DLPR](https://arxiv.org/abs/2209.04847) 启发条件预测和保留独立残差通道。[WeConvene](https://arxiv.org/abs/2407.09983) 启发分频熵模型。本实验用像素差值和整数上下文，没有复现论文网络，未使用论文公布的增益作本地成绩。
