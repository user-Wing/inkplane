# 高纹理残差研究基线

仅供本机离线实验。以 integration 的 `cb448c34ab46e839a49b5b37abd058be05702e21` 为起点，未带入该工作树未提交的修改。实验内包依赖原 R8 解码器，正式图片 CLI 无法直接读取这些研究包。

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
