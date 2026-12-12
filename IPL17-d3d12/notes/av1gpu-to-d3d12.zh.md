# av1gpu → D3D12 消融与移植地图

> **目标机器**：Windows 11 / Ryzen 7 7840HS (8C16T) / 31 GB RAM / **AMD Radeon 780M iGPU (RDNA3, 12 CU, WDDM, FL 12_2, 无 CUDA、无 tensor core、无 NVJPG)**
> **被研究对象**：[maddog107/av1gpu](https://github.com/maddog107/av1gpu) — BSD-2-Clause
> **本地克隆**：`C:\Private\Open Source Projects\InkPlane-Lab\_vendor\av1gpu`
> **commit**：`00985f45dc511beffd02c2414188342923235de7`（`v0.13.0-9-g00985f4`，2026-11-11，branch `main`）
> **本文定位**：**源码静态分析 + 理论移植代价推演**。原项目在本机**无法编译、无法运行**（无 CUDA toolkit、无 NVIDIA GPU），因此本文所有性能数字分为两类，并逐条标注来源。

## 证据分级约定

| 标记 | 含义 |
|---|---|
| **【实测】** | 直接引自仓库内 `docs/RESULTS.md`、`bench/results/**` 的日志/JSONL，或源码注释里的实测值。附文件行号。 |
| **【源码】** | 从源码结构（共享内存字节数、launch 配置、常量、算法结构）推导出的**确定事实**，非性能实测。 |
| **【推算】** | 本文作者基于前述事实做的定量估算（wavefront 并行度、带宽需求等）。假设写明。 |
| **【未核实】** | 无法在本机或离线验证的断言。**请勿直接依赖。** |

> ⚠️ **本次环境限制**：`web_search` / `web_fetch` 不可用（API 402 Insufficient Balance）。因此**没有**联网核对 GitHub issue / discussion、RDNA3 白皮书、HLSL 规范条文。凡涉及这些的推论一律标 **【未核实】**。本文对 av1gpu 的一切描述均来自本地已 clone 的源码，可复现。

---

## 0. 结论摘要（先给答案）

av1gpu 的 11.7× 加速**不是**靠某个聪明的并行算法，而是三件事叠加：

1. **批处理（batching）把 wavefront 的串行链藏起来** —— 一次 48 MP（`GP_ENCODE_MP=48`）+ 3~4 个并发 encoder（`GP_ENCODERS`），等于数千个独立 superblock 同时可跑。
2. **tile 切分直接砍掉串行链长度** —— `step = col + 2*row` 的 wavefront 里，tile 把 63×47 的 SB 网格切成 16×12，step 数从 156 降到 39。
3. **把"必须有依赖"的工作全部搬到依赖之外** —— 开环分析取代闭环搜索、`--topdown`/`--prune-41`/`--uv-shortlist`/`--tx-shortlist` 把候选筛选挪到 wavefront 之前。

**Top 3 移植风险**：
- 🔴 **R1 — `bar.sync N, 64` 命名屏障 + 跨 warp 128 线程组**（`k_recon.cuh:128,129,763-765`）。D3D12 的 `GroupMemoryBarrierWithGroupSync()` 是**整组屏障**，没有"只同步 64 个线程"的等价物。这是**唯一需要结构性重写的阻塞点**，不是语法替换。
- 🔴 **R2 — 共享内存 32 KB 上限 vs `k_recon_order` 的 48 KB 动态共享内存**（`k_recon_order.cu:12,35`）。D3D12 规范只保证 32 KB TGSM；48 KB 需要实现相关的更大上限（详见 §6.4）。降级方案（改全局内存基数排序）会让它从 ~0 成本变成有成本。
- 🟠 **R3 — `__match_any_sync`（`gpu_entropy.cu:1333`）在 AMD 上受 wave 大小约束**：HLSL `WaveMatch` 在 AMD 上要求 wave 大小 32 **【未核实】**，而 RDNA3 默认 Wave32（可设为 Wave64）。同时该 kernel 用 `__nanosleep` 自旋 + 手写环形缓冲做 **warp 间生产者/消费者**，这在 D3D12 里**没有对应原语**（无 `__nanosleep`，无序保证）。

**净判断**：这不是"把 .cu 翻译成 .hlsl"的项目。**约 60% 的 kernel 可以直接写成 HLSL CS**，`k_recon` 的 barrier 结构需要重设计，而**整体 12 CU / ~90 GB/s 的机器上，原设计的 12× 根本不会复现**——详见 §5 的定量结论（预计只能拿到 libaom 的 1.5–3×）。

---

## 1. 流水线分解：每段在哪跑、并行策略、串行点

### 1.1 全局结构

`docs/ARCHITECTURE.md:7-11` 给出的主链路：

```
files ─► ingest ─► analysis ─► partition DP ─► closed-loop recon ─► loop filters ─► entropy ─► AVIF
        (CPU parse,  (open loop,   (per 64×64)    (SB wavefront,        (deblock +       (GPU range
         GPU decode)  every shape)                 exact)               CDEF)            coder)
```

所有 per-image 状态**从 JPEG 解码后一直在显存里**，host 只调度并拼 OBU/写文件（`ARCHITECTURE.md:13-14`）。这是整个设计成立的前提：**零 host 回读**（`pipeline.cpp:703-753` 的 step 表在 host 建好后一次性上传，wavefront 全部在 device 上跑完）。

### 1.2 逐段拆解

| 阶段 | 主代码 | GPU / CPU | 并行策略 | **串行依赖在哪** |
|---|---|---|---|---|
| **Ingest (JPEG)** | `ingest/src/pipeline.cu`, `jpeg_reader.cpp`, `kernels.cu` | CPU 解析 marker + **二选一解码**：① nvJPEG/NVJPG 硬件引擎；② libjpeg-turbo 只做熵解码，IDCT 丢给 GPU | ① 硬件路径：nvJPEG batch（`hw_batch` 默认 32 图/次，`ingest_api.h:87`）② 软件路径：`idct_kernel` **一线程一个 8×8 block**（`kernels.cu:83`），`finalize_kernel` 64×16 tile、4 像素/线程（`kernels.cu:9,244`） | 无。整段全并行。【源码】 |
| **Image ops**（可选） | `encoder/src/k_imageops.cu`, `imageops.cpp` | GPU | `--trim` 一次 launch 测整批；crop+resize 融合为一次变换（`k_trim_measure`/`k_rz_v`/`k_rz_h`） | `--trim` 的**每帧裁剪决策在 host**（需要读回测量值决定裁或不裁），但只同步一次（`ARCHITECTURE.md:37-38`） |
| **Analysis（开环）** | `encoder/src/k_analysis*.cuh`, `k_an_a/b/c/d.cu`, `k_analysis_uv.cuh`, `k_pal.cu`, `k_lossless.cu` | **全 GPU** | **一个 warp 一个 (image, block position)**。所有 shape 4×4…64×64 在所有对齐位置上全评。SATD 筛选 13 个模式 → 角度 delta ±1..3 → top-K → 精确 RD → tx-type search | 无（用 **source** 边缘，不依赖重建）→ 这是设计的关键：分析完全不进入 wavefront 依赖链 |
| **Partition DP** | `encoder/src/k_dp.cuh` | GPU | **一个线程一个 64×64 superblock**（`k_dp.cuh:1`；launch `k_misc.cu:459-460`：`(nSb+63)/64, 64 threads`） | DP 内部是串行递归，但**SB 之间完全独立**。唯一的交叉是 `atomicAdd(&B.stats[5])` 统计安全网修补数（`k_dp.cuh:295`），不影响结果 |
| **Closed-loop recon** | `encoder/src/k_recon.cuh` (1782 行) + 4 个实例化 `.cu` | GPU | **一个 CTA（4 warp / 128 线程）一个 64×64 SB**；**SB 按 wavefront 步进**，每步一次 kernel launch | ⛔ **整条流水线唯一的硬串行点**：`step = sbCol + 2*sbRow`，SB (r,c) 必须等 (r−1,c+1) 完成（`ARCHITECTURE.md:92-94`；`pipeline.cpp:705-706`）。另加 **2-SB 延迟**（`gp.h:8-9` "2-SB lag"） |
| **Leaf prep（开环候选筛选）** | `encoder/src/k_leafprep.cu` | GPU | 3 个 kernel：`k_lp_index`（一 CTA 一 SB）+ `k_lp_uv` / `k_lp_tx`（**一 warp 一个 leaf**） | 无。**故意**放在 DP 之后、wavefront 之前，"把工作从 SB 的串行链搬到并行区，按并行工作的价格付费"（`k_leafprep.cu:1-5`） |
| **Loop filters** | `av1f/src/lfsearch.cu` (1804 行), `av1core/src/gpu_postfilter.cu` | GPU | deblock：**一线程一个 (plane, 4×4 边缘)**；CDEF：**一 CTA 一个 64×64**，样本 staged 进 shared（`gpu_postfilter.cu:38,65-70`）；strength 搜索：`LF_BATCH=8` 个候选/批（`lfsearch.cu:38`），`k_prune`/`k_pairs`/`k_cur`/`k_argmin` | 无（滤波在整帧重建完成后）。CDEF 的 joint greedy 搜索有几轮小 kernel 串接（`k_cur→k_pairs→k_argmin→k_shift`，`lfsearch.cu:917-975`）——这是**kernel 级**串行但每次工作量极小 |
| **Entropy** | `av1core/src/gpu_entropy.cu` (1996 行) | GPU（`--cpu-entropy` 可退 CPU） | 符号化全并行（上下文只依赖 DecisionRecord，**不依赖 CDF**，`gpu_entropy.cu:3-4`）；编码 **1 warp / tile**，窗口化 32 符号 | ⛔ **单个 tile 的算术编码是纯串行**（`ARCHITECTURE.md:136`）。靠"几百个 tile × 多图同时编码"补吞吐 |
| **AVIF mux** | `av1core/src/avif.cpp`, host | CPU | host 线程 | 无（每图独立） |

### 1.3 串行点总结（移植时最该盯的地方）

只有 **两个**真正的依赖链：

1. **k_recon 的 SB wavefront** —— 深度 = `tileW_sb + 2*tileH_sb − 1`。**tile 数是唯一能压低它的旋钮**（详见 §2.3）。
2. **单 tile 的算术编码** —— 深度 = tile 内符号数。只能靠**增加并行 tile 数**，不能靠并行化单个 tile。

第三个隐性的：**`k_entropy_win` 的 warp 内三阶段流水线**（A/B1/B2，`gpu_entropy.cu:1277-1281`），是 warp 级生产者-消费者，不是数据依赖但需要**同步原语**——这是 R3 的来源。

---

## 2. 12× 加速的真实来源

先把数字钉住。README `:25` 的官方说法：

> **12× faster than libaom on 16 CPU threads**, with about the same file size

`RESULTS.md:144-151`（L4，v0.13.0，q60）：

| Encoder | standard (~1 MP) | size range | CPU cores |
|---|---:|---:|---:|
| **av1gpu default (`GP_ENCODERS=3`)** | 113.7 | **325.4** | 0.2–0.3 |
| av1gpu `--small-preset none`, `GP_ENCODERS=4` | **237.4** | 379.1 | 0.3–0.4 |
| av1gpu `turbo3 --small-preset none` | | **459.7** | 0.5 |
| libaom speed 6, 16 × avifenc `-j 1` | 21.1 | 28.8 | 16 |
| libaom speed 9, 16 × avifenc `-j 1` | 166.1 | 187.6 | 16 |

`325.4 / 28.8 = 11.3×`；README 的 11.7× 来自 `bench/results/aws-g6-l4-v0130/speed/core.jsonl` 的 337.0/28.8。
**关键前提**：**11.7× 的分母是 libaom speed 6**（同文件大小档，28.8 MP/s），不是 speed 9。对 speed 9（188 MP/s）：
- default（337 MP/s）只有 **1.8×**（337/188）；
- `turbo3 --small-preset none`（459.7 MP/s）才有 **2.4×**（459.7/188）。

README `:107` 的 "2.5× as fast as both" 指的是 **turbo3（460 MP/s）对 libaom speed 9 / SVT-AV1 preset 9**，**不是 default 对 speed 9**。这个区别很重要：**"12×" 是"同画质对慢速参考"的比值，不是"对最快 CPU 编码器"的比值。**

### 2.1 有多少图在飞（`GP_ENCODERS` / `GP_ENCODE_MP` 批处理）

**源码事实【源码】**：

| 参数 | 默认值 | 位置 |
|---|---|---|
| `GP_ENCODE_MP` | **48.0** MP / GPU batch | `batch.cpp:460` |
| `GP_ENCODE_IMGS` | 192 图 / batch | `batch.cpp:461` |
| `GP_ENCODERS` | **3**（并发 encoder，各自独立 CUDA stream） | `batch.cpp:552` |
| `GP_INGEST_INFLIGHT` | 24 | `batch.cpp:353` |
| 每个 encoder 可持有的 ingest batch | `max_inflight/(nEnc+1)` | `batch.cpp:555` |
| GPU 显存需求 | **约 1 GB**（+JPEG 解码 0.6 GB） | `README.md:546`；lossless：**1 GB/MP**（`av1gpu.cpp:88`） |
| batch→entropy 队列深度 | 3 | `batch.cpp:545` |

**为什么这能隐藏 wavefront**：一个 48 MP 的 batch 在 4:4:4/4:2:0 下约 48e6/4096 ≈ **11,700 个 64×64 SB**。即使单个 tile 内的 wavefront 有 39 步（见下），每步平均仍有 `11700/(39×tile数)` 个 SB 可并行；4 个 encoder 再 ×4。

**实测证据**：
- `RESULTS.md:144-147`：`GP_ENCODERS` 2→3→4 = 108.4 / 113.7 / 114.3 MP/s（standard）与 295.3 / 325.4 / **337.4**（size range）。**4 > 3 > 2**，且 size range 收益更大（图大 → wavefront 更受限 → 更多并发更有用）。
- `RESULTS.md:155-156`："Four concurrent encoders ran 4 % faster than three on the size range and the same on the standard set; two were 9 % and 5 % slower."
- `RESULTS.md:1220-1222`（RTX 5090）：size range "4 encoders beat the default 3 by 8–14 %"。
- `ARCHITECTURE.md:115-117`：wavefront kernel 走高优先级 stream（`cudaStreamCreateWithPriority`，`pipeline.cpp:283-284`），"so the next batch's analysis fills the gaps"。

> ⚠️ **重要**：`GP_ENCODERS=4` 只快了 4%。这说明 **48 MP batch 本身已经把 GPU 喂饱了**，`GP_ENCODERS` 是"填缝"而非"主引擎"。移植到 12 CU 时，**批大小才是主旋钮，encoder 数是次要的**。

### 2.2 SATD 筛选 + top-K 候选短名单

四层剪枝，**全部是"用便宜的开环代价换掉昂贵的闭环搜索"**：

| 机制 | 开关/默认 | 剪掉什么 | 实测收益 |
|---|---|---|---|
| **SATD screen** | 始终开启 | 13 个 luma 模式 × 所有 shape → 只留 top-K（`k_analysis.cuh:594-620`）。SATD = 4×4 Hadamard 绝对和 × 0.25（`k_analysis.cuh:45-63`），`J_s = SATD + satdLambda*sqrt(lambda)*bits` | 无单独测量（是基线的一部分） |
| **角度 delta** | `--deltas` | 只在最佳 2 个方向模式周围取 ±1..3（共 12 个额外候选，`k_analysis.cuh:601-615`），不是全 8 方向 × 7 delta | — |
| **`--topdown 1`** | **base/turbo 默认开** | 形状分组分析：先 ≥16 边长的 shape，DP 后只在"覆盖叶边长 16"的 16×16 cell 里分析边长 8 的 shape，再在 8×8 cell 里分析边长 4 的 | `RESULTS.md:1035`：default +5.6 % MP/s / +0.01 % size；`base` **+36.3 %** / +0.06 % |
| **`--prune-41 10`** | base/turbo 默认开 | 4:1 形状（16×4 … 64×16）只在"该节点的 2:1 分割代价 ≤ 其它最佳 × 1.10"时才分析 | `RESULTS.md:1036`：`base` +7.1 % / −0.01 % |
| **`--uv-shortlist 3`** | base/turbo 默认开 | chroma 模式在**开环**先筛，闭环只对 top-3 + CfL 做精确 RD | `RESULTS.md:1034`：+4.0 % / +0.23 % |
| **`--tx-shortlist 4`** | base/turbo 默认开 | luma tx-type 开环排序，闭环只试 top-4（按变换域 L1 排序，`k_leafprep.cu:42` `LP_TX_L1`） | 同上（合并计） |
| **`--pruneFlat`** | faster 及更快 | 16×16 区域内 8×8 方差全小 → 跳过 <16×16 的 shape | — |
| **`--screenSub 2`** | turbo 默认 | ≥256 像素的 block 用棋盘格 2× 亚采样 SATD（`k_analysis.cuh:595`） | — |
| **`--pruneVar`** | faster 及更快 | 源方差过大的 block 直接跳过 | — |

**真实剪枝比例**：代码里**没有**输出"分析了多少个 block / 总共多少个"的计数器，因此**无法从仓库直接给出一个全局剪枝百分比【未核实】**。能确定的是结构性事实：

- `--topdown` 的第二阶段只分析"一个 DP leaf 边长 ≤16 的 16×16 cell"（`an_stage.h:5-7`）。一个 64×64 SB 若被判为一个 64×64 leaf（平坦照片常见），则**16 个 16×16 cell 里 0 个**会进入 shape-8 阶段。
- `k_an_list` 用 `__ballot_sync` + `atomicAdd` 把"存活"block 压成紧凑列表（`k_an_x.cu:53-59`），launch 时按**最坏情况**开 grid（`k_an_x.cu:27-29`），kernel 内 `if (gb >= __ldg(X.count)) return`（`k_analysis.cuh:520`）——所以**线程数是全量，实际工作量是剪枝后**。
- 有专门的 debug 输出：`GP_DEBUG_STAGES=1` 会打印 `stages: {W}x{H} listed {n} of {total}`（`pipeline.cpp:790-800`）。**这是唯一能拿到准确剪枝率的途径，需要在有 NVIDIA GPU 的机器上跑一次**。仓库 `bench/results/**` 里**没有**这些行（我已全库 grep 确认）。

> 📌 **行动项**：要拿到精确剪枝率，需在任意 CUDA 机器上 `GP_DEBUG_STAGES=1 av1gpu ...` 跑一次。本机做不到。

**总体收益（实测）**：四个开关全开 `RESULTS.md:1037`：
- default preset：**+10.5 %** MP/s，+0.23 % size
- `--preset base --small-preset none`：**+42.9 %**（83.0 → 118.6 MP/s），+0.36 % size

### 2.3 Tile 并行与它对 wavefront 的影响

**源码事实**【源码】：默认 tiling 是 **4×4 = 16 tiles，仅对 ≥2 MP 的图**（`--tiles 2,2,2`，`README.md:526-527`；`turbo/turbo2/turbo3` 都有）。`base`/`slow` 只使用 AV1 强制的 tiling（>4096 px 宽 或 >9.4 MP）。

tile 在 wavefront 里的作用（`pipeline.cpp:705-706`）：
```cpp
// wavefront per tile (tiles are independent for prediction and contexts): step = col + 2 * row
// relative to the tile origin, so every tile of every image starts at step 0.
```
**注意 `2 * row`**：这不是标准 JPEG 式 `row+col` wavefront，而是**每行权重 2**——因为 4:2:0 下 SB (r,c) 依赖 (r−1,c+1)（上右），所以行推进比列慢一半。步骤数 = `tileW + 2*tileH − 1`。

**我的定量推算【推算】**（假设 12 MP 图 = 4000×3000 → 63×47 SB = 2961 SB；k_recon 每 CTA 22.3 KB shared，见 §6；12 CU × 2 CTA/CU = **24 个并发槽位**）：

| tiling | tile 尺寸(SB) | wavefront 步数 | 平均每步并发 SB | 24 槽位利用率 |
|---|---:|---:|---:|---:|
| 1×1（无 tile） | 63×47 | **156** | 19.0 | 79% |
| 2×2 | 32×24 | 79 | 37.5 | 100% |
| **4×4（默认）** | 16×12 | **39** | 75.9 | 100% (峰值 192) |
| 8×8 | 8×6 | 19 | 155.8 | 100% (峰值 384) |

1 MP 图（1024×768 → 16×12 SB = 192 SB）：

| tiling | 步数 | 平均并发 | 24 槽位利用率 |
|---|---:|---:|---:|
| 1×1 | 39 | 4.9 | **21%** |
| 2×2 | 19 | 10.1 | 42% |
| 4×4 | 9 | 21.3 | **89%** |

**这解释了两件实测事实**：
1. `README.md:534-536`：4×4 比 2×2 **+12 %**，8×8 **+17 %**（L4，58 SM）。**因为 L4 有 232 个并发槽位，2×2 的峰值并发（96）都填不满**——所以 tile 收益在 L4 上来自"缩短串行链长度"。
2. `RESULTS.md:537-538`：RTX 5090（170 SM）上 4×4 比 2×2 **+39 %**——SM 越多，串行链越是瓶颈，tile 收益越大。**这直接预示了 12 CU 上 tile 收益的方向会相反**：12 CU 只有 24 槽位，4×4 已经远超饱和（峰值 192），再切 tile 只损失压缩率、不换速度。

**代价（实测）**：4×4 vs 2×2 是 **+0.58 % BD-rate**（`README.md:535-536`，SSIMULACRA2，2 MP 以上照片）。

**L4 参考点的坑**：`RESULTS.md:1228-1230`（RTX 5090）"With `--prof`, the reconstruction used **5–12 %** of the GPU's CTA-cycle capacity, so the wavefront's serial chain is the limit there"。也就是说**在大 GPU 上 k_recon 的算力是浪费的，瓶颈纯是调度**。这反过来说明：**在小 GPU 上 k_recon 会变成算力瓶颈**——这是移植时最需要重新测的一点。

### 2.4 GPU 算术/区间编码器设计（最关键的技术）

这是全项目最精巧的部分。`av1core/src/gpu_entropy.cu`。

**为什么能并行**：AV1 的所有 intra 语法**上下文只依赖编码决策（DecisionRecord），从不依赖 CDF 当前值**（`gpu_entropy.cu:3-4`）。所以符号化可以 1 线程 / block 全并行：

| kernel | 并行度 | 干什么 |
|---|---|---|
| `k_blocks` | 1 线程 / block | frame / tile / 全局 txb 索引 / SB 起点 / decode-order 检查（`:892`） |
| `k_sbs` | 1 线程 / SB | SB 的 block 范围（`:929`） |
| `k_tiles` | **1 warp / tile** | tile 范围 + **delta-q CurrentQIndex 链（warp scan）**（`:955`） |
| `k_maps` | 1 线程 / block | 4×4 mode-info maps（`:103`） |
| `k_txctx` | 1 线程 / txb | eob / culLevel / dcCategory → 每平面 4×4 上下文图（`:205`） |
| `k_txsym` | 1 线程 / txb | 系数语法（183 行，`:278`） |
| `k_sbsym` | 1 线程 / 64×64 SB | partition walk + mode info 语法（`:732`） |
| `k_palsym` | — | palette 颜色（`:157`） |

符号流顺序由 **count pass → CUB `ExclusiveSum` → emit pass** 保证（`:14`；调用点 `:1800,1815,1822`）。**这是全项目唯一的 CUB 依赖**，只有 3 处 `cub::DeviceScan::ExclusiveSum`。

**编码器的核心创新是 `k_entropy_win`（`:1297`，158 行）**：

> Three warps per tile: warp 0 computes the coded words of 32-symbol windows (phase A, CDF adaptation) into a shared ring; warp 1 lane 0 runs the range of the coder over them (phase B1: the serial chain from symbol to symbol) into a second ring, and warp 2 lane 0 the low end, carries and bytes (phase B2). **The per-window cost is max(A, B1, B2) instead of A + B.**（`:1277-1281`）

拆开看：

1. **窗口化（32 符号 / 窗口）**：把串行链切成 32 符号的块。CDF 自适应可以在窗口内**按 CDF 分组并行**（`WinShared::sw[32]`，`:1286`）。
2. **warp 内 CDF 分组**：`__match_any_sync(0xFFFFFFFFu, key)`（`:1333`）把"共享同一 CDF"的 lane 归成一组，组内**第一个 lane** 按流顺序应用该组的 CDF 更新（`win_group<N>`，`:1341-1342`），CDF 保持在寄存器里。`key = kind == BOOL ? 0x10000|lane : off`（`:1332`）。
3. **双环形缓冲做流水**：`ring[8][32]`（coded words）+ `ring2[8][32]`（B1→B2 的 `(r-u) | d<<16`）。`AV1G_WIN_RING = 8`（`:1282`）。
4. **自旋等待用 `__nanosleep`**：`while ((int)w - vload(&W.cons) >= AV1G_WIN_RING) __nanosleep(32);`（`:1324`，另 `:1356,1394`）。用 `volatile` 读写 + `__threadfence_block()`（`:1347`）实现 warp 间 handoff。
5. **区间编码器本身（`Rc64`，`:1017-1063`）**：libaom 当前的 `od_ec` 64-bit 窗口形式，"up to 7 bytes flushed at once when 40+ bits are pending, carries propagated backwards"（`:1013-1016`）。**用预计算的 `(fl, fh)` 字节对喂进去**，避免编码器自己去查 CDF——这样 B1 的串行链只剩"range 归一化 + 进位"。
6. 有 `Rc32`（`:1081`）32-bit precarry 版本作 A/B 对照（`g_entropy_mode=4`，`:2025`）。

**关键数字【源码】**：
- 每 tile 一个 CTA = **96 线程 = 3 warp**（`kWinThreads = 96`，`:1291`）。
- CDF 状态 = `av1g_cdfs` = **12,512 B = 12.2 KB**（我从 `cdfctx.h:12-88` 的 54 个数组成员逐个累加算得：6256 × uint16）。`kWinSmem = 12,512 + 2,192 = 14,704 B ≈ 14.4 KB`（`:1290`）。
- tile payload 容量 = `symbols/2 + 256` bytes（`:1000`）。

**tile 级并行的量级**：默认 4×4 tiling 下，一个 48 MP batch ≈ 11700 SB，4:2:0 下一 tile = 16×12 SB → **每个 batch 约 700~1200 个 tile**，`k_entropy_win<<<nTiles, 96, kWinSmem>>>`（`:1817`）一次全发。**"hundreds of tiles of many images at once"（`ARCHITECTURE.md:136`）就是这个意思。**

**实测【实测】** `RESULTS.md:609`："One image at a time is limited by the GPU entropy coder (**about 126 ms for a Kodak image**)" —— 单图熵编码是短板，批处理才救回来。

**从 batch stats 看熵编码的真实占比【实测】**（`bench/results/aws-g6-l4-v0130/logs/speed/core.jsonl`，1434 MP / 300 图，4 encoders）：

| 配置 | analysis | dp | **recon** | pack | postfilter | entropy GPU |
|---|---:|---:|---:|---:|---:|---:|
| size_range/default_enc4 | 22.2% | 2.5% | **60.1%** | 1.0% | 14.1% | 4.3 s（vs recon 8.1 s） |
| size_range/nosmall_enc4 | 18.2% | 3.0% | **56.5%** | 1.1% | 21.2% | 3.7 s（vs 7.0 s） |
| size_range/turbo3ns_enc4 | 19.4% | 0.5% | **53.4%** | 1.6% | 25.2% | 3.2 s（vs 4.5 s） |
| 420_10 | 23.1% | 2.7% | **56.6%** | 1.3% | 16.3% | 4.2 s |
| 444_10 | 19.2% | 2.5% | **58.6%** | 1.2% | 18.6% | 5.0 s |

> **结论**：**k_recon 占 GPU 时间 53–60%**，是绝对主成本。analysis 18–23%，postfilter 9–25%（随 preset 变化剧烈），**entropy 在 GPU 上只占 ~30–40%（相对 recon）且与 recon 在不同 stream 上重叠**。DP <3%，pack ~1%。
>
> 注意 `gpu_total_ms` 是各段之和（含重叠），`encode_wall_ms` 是墙钟。例如 enc4 的 gpu_total 14,154 ms vs encode_wall 14,160 ms——**几乎完全串行**，说明这些段在同一 stream 上（recon 的 wavefront 步进本身就是串行的）。而 entropy 走独立线程 + 独立 stream，`entropy_wall 4,379 ms` 与 recon 8,090 ms **重叠**。

### 2.5 Deblocking + CDEF strength search on GPU

`av1f/src/lfsearch.cu`（1804 行，**23 个 kernel**，是 kernel 最多的文件）。

**Deblocking 搜索**：
- 候选等级用 av1core 的 bit-exact GPU deblocker 应用到**划痕副本**，对源图算 per-plane SSE（`k_sse`，`:109`）。
- `LF_BATCH = 8` 个候选取值/批（`:38`）。
- **融合路径** `k_lf_tiles_1p` / `k_lf_tiles2`：一个 CTA 处理一个 plane / SB 区域，"(edge, line), and one reduction for all planes"（`:170-172`）。
- `k_lf_pick`（`:1103`）对每 plane 的 64 个等级取 argmin（ties 取最低）。
- `FROM_Q` 模式复现 libaom speed 6（`ARCHITECTURE.md:122`）。

**CDEF 强度搜索** —— 这是真正巧妙的优化：
```
CDEF: directions once (av1g_gpu_cdef_dir), then k_cdef_sse, one CTA per 64x64: for every pixel of
a filtered 8x8 the primary contribution per primary strength (variance-adjusted for luma) and
the secondary contribution per secondary strength are computed once for the two tap sets
(block direction, used when pri != 0; direction 0, used when pri == 0), so all npri x nsec
candidates cost ~npri*4 + nsec*16 constrain() calls per pixel instead of 12 per candidate.
```
（`lfsearch.cu:6-11`）

**量化一下【源码】**：朴素做法是 `npri × nsec × 12` 次 `constrain()`/像素；av1gpu 是 `npri×4 + nsec×16`。libaom 典型 `npri=4, nsec=4` → 朴素 192 次 vs av1gpu **80 次 → 2.4× 减少**。这就是"所有候选共享中间量"的经典优化。
- 每-SB 的 SSE 表喂给 libaom 的 joint greedy preset 搜索（`search_one_dual` + refinement），在 GPU 上跑：`k_cur`（`:917`）→ `k_pairs`（`:929`）→ `k_argmin`（`:946`）→ `k_shift`（`:971`）。
- CDEF 表有几个版本：`k_cdef_sse`（8-bit）、`k_cdef_sse_t`（tiled，4:4:4）、`k_cdef_sse_t10`（10-bit）。
- `k_prune`（`:1049`，`__launch_bounds__(1024)`）：穷举搜索的候选剪枝，每 plane 贪心选 K 个最能覆盖 SB 的强度。
- `k_select_small`（`:994`，`__launch_bounds__(1024)`）：小候选集（pairs ≤256）**避免 ~300 次微型 launch**。

**应用阶段**在 `av1core/src/gpu_postfilter.cu`：`k_mark` → `k_deblock`（一线程/4×4 边缘，`blockIdx.z` = plane）→ `k_cdef_dir` → `k_cdef`（一 CTA/64×64，staged 进 shared）。

### 2.6 "一 warp 一 block/SB" 与 persistent kernel 模式

**确实大量使用"一 warp 一 block"**【源码】：

| Kernel | 粒度 | 证据 |
|---|---|---|
| `k_analysis<W,H>` | **一 warp 一 (image, block position)** | `k_analysis.cuh:1` |
| `k_analysis_small` | 128 线程 CTA，但 `__launch_bounds__(128,6)` → 6 CTA/SM | `k_analysis_small.cuh:317,321` |
| `k_analysis_uv` | 一 warp 一 block | `k_analysis_uv.cuh:28` |
| `k_pal_an` | 一 warp 一 block，`__launch_bounds__(32)` | `k_pal.cu:1-2,127` |
| `k_lp_uv` / `k_lp_tx` | 一 warp 一 leaf | `k_leafprep.cu:25,45` |
| `k_ll_shape` | 一 warp 一 (shape, block)，lane 铺 66 个候选 | `k_lossless.cu:10` |
| `k_sbsym` | **一线程一 SB**（不是 warp），`<<<grid(nSb,32), 32>>>` | `gpu_entropy.cu:1786` |
| `k_tiles` | 一 warp 一 tile | `gpu_entropy.cu:1742` |
| `k_entropy_win` | **3 warp 一 tile** | `gpu_entropy.cu:1291` |

**Persistent kernel：明确没有。** 相反，**刻意反着做**：

> `k_an_a.cu:74`（同样注释见 `k_an_b.cu:19`, `k_an_c.cu:15`, `k_an_d.cu:18`, `k_an_uv.cu:12`）：
> `// non-persistent grid: short CTAs let the hardware scheduler interleave other streams (recon wavefronts)`

即：**故意用非持久化 grid + 短 CTA**，让硬件调度器能把下一个 batch 的 analysis CTA 塞进 recon wavefront 的空隙。这是个**与"persistent kernel 省 launch 开销"完全相反的设计选择**，原因是他们的瓶颈是**延迟/串行链，不是 launch 开销**。

不过 `k_analysis` 的 kernel 体**内部**仍是 grid-stride 循环：
```cpp
for (uint32_t gi = blockIdx.x * NW + warp; gi < nTotal; gi += gridDim.x * NW)   // k_analysis.cuh:521
```
—— 有 persistent 的**能力**，但 launch 时按最坏情况开满 grid（`k_an_a.cu:73-75`），所以实际不持久。

**唯一的"排序"**：`k_recon_order`（`k_recon_order.cu:14`）在每个 wavefront step 内**按 leaf 数降序**重排 SB（"longest first"），避免长 SB 拖尾。**它用手写 O(n²) 排名而不是 CUB 排序**（`:24-29`：`for j in 0..n: r += keys[j] > k || ...`），因为 n ≤ 6144 且必须在 device 上无 host 往返。注释给了实测：**"a superblock takes about 207 us + 56 us per block"**（`k_recon_order.cu:4`）—— 这是全仓库少见的 per-SB 成本数字。

---

## 3. 成本模型（measured / derived）

### 3.1 官方发布的吞吐（【实测】）

见 §2.1 的 `RESULTS.md:144-151` 表。补充关键点：

| 指标 | 值 | 出处 |
|---|---|---|
| L4 开发机，默认 | **325.4 MP/s**（size range），113.7（standard ~1MP） | `RESULTS.md:144` |
| L4 最高 | 459.7 MP/s（`turbo3 --small-preset none`, 4 enc） | `RESULTS.md:149` |
| L4 能效 | 95–100% SM 利用率，67–72 W，**0.21 J/MP** | `RESULTS.md:153-155` |
| L4 recon 占 CTA-cycle 容量 | **5–12%**（RTX 5090 测得，`--prof`） | `RESULTS.md:1228-1230` |
| RTX 5090 | 225.8 / 462.2 MP/s | `RESULTS.md:1210,1215` |
| 4:4:4 代价 | **−15~18 %** | `RESULTS.md:1239,1241` |
| 10-bit 代价 | **≈0** | `RESULTS.md:1240,1244` |
| 漫画（线稿） | 只有照片的 **60–70 %**，recon 工作量 **3.5×/SB** | `RESULTS.md:1257-1258` |
| 单图熵编码 | **~126 ms / Kodak 图** | `RESULTS.md:609` |
| 单 SB recon | **207 µs + 56 µs/block** | `k_recon_order.cu:4`（源码注释） |

### 3.2 每阶段 GPU 时间占比（【实测】，见 §2.4 表）

**recon 53–60% / analysis 18–23% / postfilter 9–25% / dp 0.4–3% / pack ~1% / entropy（独立流，与 recon 重叠）**

### 3.3 recon 的 9 个内部相位（【实测】）

`pipeline.cpp:1093-1094` 的名字 + `bench/results/aws-g6-l4/logs/**--prof.log` 的实测百分比：

```
luma setup | luma pass1 | luma pass2 | luma final | chroma edges+CfL | chroma SATD | chroma RD | chroma final | maps+record
```

两套实测数据（分别来自 `images_std_enc1--prof.log` 与 `images--prof.log`）：

| 相位 | standard set | size range |
|---|---:|---:|
| luma setup | 6.4% | 7.1% |
| luma pass1 | 0.8% | **0.5%** |
| luma pass2 | **21.8%** | 13.8% |
| luma final | **21.4%** | **30.5%** |
| chroma edges+CfL | 6.9% | 5.7% |
| chroma SATD | 9.9% | 9.4% |
| chroma RD | **20.1%** | 19.3% |
| chroma final | 10.0% | 11.6% |
| maps+record | 2.7% | 2.0% |

> **读法**：`luma final`（30.5%）是最终量化 + 精确反变换 + 重建，**不可再省**（这是 bit-exact 约束）。`luma pass2` + `chroma RD` 合计 ~33–42% 是**搜索**——这正是 `--tx-shortlist`/`--uv-shortlist` 攻击的目标，也解释了它们为什么值 4%。**移植到 D3D12 时，应该优先移植"搜索"部分并且优先在那里加剪枝**。

### 3.4 移植到 12 CU 的理论带宽预算【推算】

必须算清楚"什么是带宽 bound"。

**数据量（12 MP 4:2:0 8-bit 图）**：
- 源平面：4000×3000 × 1.5 B/px = **18 MB**
- 重建平面：18 MB
- 4×4 上下文图：mode/skip/mi_size/tx × 2 + culLevel/dcCategory × 3 ≈ (750k×4) + (250k×3×2)... 简化约 **5–8 MB**
- 系数：`GP_SB_COEFFS=6144` int16/SB × 2961 SB = **36 MB**
- deblock/CDEF 划痕：`LF_BATCH=8` × (luma + 2×chroma) = 8 × 27 MB = **216 MB**（!!）

**k_recon 每个 SB 的最小流量**（一次读源 + 一次写重建 + 上下文读写）：
```
64×64 luma = 4096 B + 2×32×32 chroma = 2048 B → 6144 B/plane-set
读源 6 KB + 写重建 6 KB + 上下文 ~2 KB + 系数 ~12 KB ≈ 26 KB / SB
```
2961 SB × 26 KB ≈ **77 MB / 图**。12 MP 图 → **6.4 KB/MP**……按 90 GB/s 算，**77 MB 只需 0.86 ms**。而 L4 上 12 MP 的 recon 约 8090 ms/1434 MP × 12 ≈ **68 ms**。**→ recon 不是带宽 bound，是算力/延迟 bound。** 这是个重要的好消息：**iGPU 的 90 GB/s 不会成为 recon 的硬墙**。

**但 analysis 是另一回事**：所有 shape 全评 = 22 个 shape × 各自位置数。以 16×16 为例：12 MP 图有 4000/16 × 3000/16 = 46,875 个位置。总 block 数按面积加权约 **~15 万~25 万个 block/图**，每个 block 读 64×64 级邻域边缘 + 做 13+12 次 SATD + K 次完整 RD。这个流量靠 L2/LDS 扛，在 12 CU（L2 约 6 MB【未核实】）上**会显著恶化**——原设计假定大 GPU 的 L2（L4: 48 MB）能吃掉重复边缘读取。

**3.5 一句话成本模型**

> **av1gpu 的成本 ≈ 60% k_recon（延迟 bound，被 wavefront 串行链限制）+ 20% analysis（算力/带宽混合）+ 15% loop filter（带宽 bound，划痕副本）+ 5% 其它；entropy 独立流重叠。**
> 争辩：在 12 CU / 90 GB/s 上，**analysis 和 loop filter 会因为 L2 变小、带宽变小而相对变贵**，recon 因为算力变小而绝对变贵。**没有一段会因为带宽而"免费"。**

---

## 4. 逐 kernel 移植地图

完整机读版见 **`av1gpu-kernels.json`**（84 个 kernel 条目）。本节给 CUDA 构造 → D3D12/HLSL 映射的通用规则 + 逐 kernel 的 `d3d12_port` 分类与理由。

### 4.1 CUDA 构造 → D3D12/HLSL 等价物总表

| CUDA 构造 | 仓库内出现次数【源码】 | D3D12/HLSL 等价物 | 移植摩擦 |
|---|---|---|---|
| `__shfl_xor_sync(mask, v, o)` | **~40 处**（最高频） | `WaveReadLaneAt(v, lane)` 手动算 lane；或 `WaveActiveSum/Max`（但语义是**全 wave**） | 🔴 **高**：CUDA 的 `xor` 蝶式归约 + **子集 mask**（见下条）在 HLSL 里没有直接对应。AMD 上 `WaveActiveSum` 要求全 wave 活跃【未核实】 |
| **子集 mask**（`0xffffu << (lane&16)` 半 warp，`L.m`） | `rc_eval.cuh:25-49`、`k_recon.cuh` | **无等价物**。D3D12 无"活动掩码"概念 | 🔴 **高**：`rc_half_lanes()`（`rc_eval.cuh:26-29`）用半 warp mask 做归约，HLSL 只能靠 `WaveActiveSum` + 手动处理非目标 lane，或者用 groupshared |
| `__ballot_sync(0xFFFFFFFF, p)` | 6 处（`k_an_a.cu:48`, `k_an_x.cu:53`, `k_leafprep.cu:149`, `k_lossless.cu:231,237`, `pal_dev.cuh:38`） | `WaveActiveBallot(p)` 返回 `uint4`（4×32 bit） | 🟢 **低**：语义完全对应。用 `.x` 取低 32 lane |
| `__popc(m & ((1u<<lane)-1))` | 4 处 | `WavePrefixCountBits(p)` **直接对应**（前缀计数） | 🟢 **低**：这是最干净的映射 |
| `atomicAdd(&L.count, __popc(m))` + `__shfl(base,0)` | 4 处 | `InterlockedAdd` + `WaveReadLaneAt(base, 0)` | 🟢 **低** |
| `__match_any_sync(0xFFFFFFFF, key)` | **1 处但极关键**（`gpu_entropy.cu:1333`） | `WaveMatch(key)` 返回 `uint4` | 🟠 **中**：**AMD 上需要 wave size 32【未核实】**；且它决定 CDF 分组，语义错了整个熵编码错 |
| `__reduce_max_sync` | 1 处（`gpu_entropy.cu:1337`，只在 `PROF` 宏内 → **实际不编译**） | `WaveActiveMax` | 🟢 **低**（可删） |
| `__syncthreads()` | 201 处（k_recon 74, lfsearch 33, analysis 20, gpu_entropy 16） | `GroupMemoryBarrierWithGroupSync()` | 🟢 **低**：语义对应 |
| `__syncwarp(mask)` | 多处 | **无直接等价物**。HLSL 有 `WaveBarrier()` 但那是整 wave，且是 `SM 6.0` 的 `WaveIsFirstLane` 类 | 🟠 **中**：CUDA 的 `__syncwarp` 常被编译器当 no-op 优化掉（同 warp 内锁步），可**直接删除**大部分；但配 `volatile` 做 warp 间 handoff 时不能删 |
| **`bar.sync N, 64`**（命名屏障 + 线程数） | **5 处**（`k_recon.cuh:128,129,763,764,765`） | **无等价物** | 🔴 **阻塞**：这是 R1 |
| `__shared__` / `extern __shared__` | 63 处 | `groupshared`（32 KB 上限）/ 无"动态 groupshared" | 🟠 **中**：见 §6.4 |
| `__nanosleep(32)` | 3 处（`gpu_entropy.cu:1324,1356,1394`） | **无等价物** | 🟠 **中**：warp 间自旋等待，D3D12 无法保证前向进度（forward progress）→ **可能死锁** |
| `__threadfence_block()` | 1 处（`gpu_entropy.cu:1347`） | `DeviceMemoryBarrierWithGroupSync()` / `GroupMemoryBarrierWithGroupSync()` | 🟠 **中**：作用域语义需要核对 |
| `__ldg(ptr)`（只读缓存提示） | **~30 处**（transform 矩阵 `dev_tx.cuh`、`rc_eval.cuh`、`k_analysis.cuh`、`kernels.cu`） | 无直接等价物；用 `ByteAddressBuffer`/`StructuredBuffer` SRV，或 `ResourceDescriptorHeap` | 🟢 **低**：SRV 本身就是只读路径 |
| `__constant__` | 4 处（`lfsearch.cu`, `k_lossless.cu`×2, `kernels.cu`） | root constants / CBV | 🟢 **低** |
| `cub::DeviceScan::ExclusiveSum` | **3 处**（`gpu_entropy.cu:1800,1815,1822`） | **无直接等价物**。需手写两趟 scan（block 内 Hillis-Steele + block 间 partials）或单 CTA 串行 scan（n 小时可接受） | 🟠 **中**：3 次全局 scan，每次 n = nItems / nTiles，可达数百万 → 需要真正的并行 scan |
| `__launch_bounds__(nt, minBlocks)` | 多处 | `[numthreads(nt,1,1)]` + `groupshared`/寄存器预算管理 | 🟠 **中**：D3D12 **无"每 SM 最少几个 group"的可执行保证**，只能靠 occupancy 试 |
| 纹理（`cudaTextureObject_t` / `tex2D`） | **0**（只有 `__ldg`） | — | 🟢 **无摩擦**：**完全不用纹理**，这是好消息 |
| `__half` / `half2` / fp16 | **0** | — | 🟢 **无摩擦**：**全整数/float32 计算，不用 fp16** |
| `int8_t` packed math (`dp4a`, `__vsubss4`) | **0**（`int8_t` 只用作数据结构，非 SIMD 计算） | — | 🟢 **无摩擦** |
| tensor core / `wmma` / `mma_sync` / `__movmatrix` | **0** | — | 🟢 **无摩擦** |
| 动态并行 / `cudaLaunchDevice` | **0** | — | 🟢 **无摩擦** |
| cooperative groups / `cg::` / cluster | **0** | — | 🟢 **无摩擦** |
| `cudaGraph` | **0** | — | 🟢 **无摩擦**（D3D12 有 bundle/indirect，但不需要） |
| VMM / `cudaMallocAsync` / pool | 31 处（内存管理，不在 kernel 内） | D3D12 有 placed resources / heap 管理，等价 | 🟢 **低** |

**总结：这是我看过的"最容易移植"的 CUDA 代码库之一。** 没有 fp16、没有 tensor core、没有纹理、没有动态并行、没有 cooperative group、没有 CUB 排序、没有 cluster。**全部是整数 + float32 的普通 SIMT 代码。** 摩擦集中在**三处**：子集 mask 归约、命名屏障、warp 间自旋。

### 4.2 逐模块移植分类

`d3d12_port` 三档定义：
- **`direct-hlsl`** — 语义一一对应，改语法即可（主要是 `__shfl_xor_sync` → `WaveReadLaneAt` 或手写蝶式，`__ballot_sync` → `WaveActiveBallot`）。
- **`needs-wave-rewrite`** — 依赖 warp 内子集 mask / 自旋 handoff / 特殊 warp 编排，需要重新设计 wave 级算法。
- **`needs-serial-rethink`** — 串行依赖 + 需要跨 group 同步/命名屏障，或依赖 D3D12 无法保证的前向进度。

#### 🟢 `direct-hlsl`（约 60 个 kernel）

| 模块 / kernel | CUDA 构造 | D3D12 等价 | 说明 |
|---|---|---|---|
| `ingest/src/kernels.cu`: `idct_kernel`, `finalize_kernel`, `act_remap_kernel`, `act_pixel_kernel` | `__ldg`, `__shared__`, `__launch_bounds__` | SRV + `groupshared` + `[numthreads]` | 纯像素级 DSP，无 warp 特殊用法。**但注意**：`idct_kernel` 依赖 libjpeg-turbo 的 pinv 质量系数 staging（CPU 侧），D3D12 版本仍需 CPU 侧熵解码 |
| `k_analysis.cuh`: `k_analysis<W,H,...>` | `__shfl_xor_sync`（`warp_sum`/`warp_argmin`）、`__syncwarp`、`__shared__ ASmem`、`__ldg` | `WaveReadLaneAt` 蝶式 / `WaveActiveSum`+`WaveActiveMin`；`groupshared`；SRV | **只用到全 warp 归约**（`0xffffffff` mask），没有子集 mask → 直接映射。`__syncwarp` 可删。**这是 analysis 的主力** |
| `k_analysis_small.cuh`: `k_analysis_small`, `k_analysis_small6` | 同上 | 同上 | 4×4/4×8/8×8/8×4/4×16/16×4 一线程一 block 版本 |
| `k_analysis_uv.cuh`: `k_analysis_uv` | 同上 | 同上 | chroma 预分析 |
| `k_an_a.cu`: `k_live16` | `__ballot_sync`, `__popc`, `atomicAdd`, `__shfl_sync` | `WaveActiveBallot` + `WavePrefixCountBits` + `InterlockedAdd` + `WaveReadLaneAt` | **教科书式映射**，几乎 1:1 |
| `k_an_x.cu`: `k_an_list` | 同上 | 同上 | 同上 |
| `k_dp.cuh`: `k_dp` | 1 线程/SB，无 warp intrinsic，1 处 `atomicAdd` | `[numthreads(64)]`, `InterlockedAdd` | **朴素 SIMT**，直接映射。225 行但都是标量递归 |
| `k_misc.cu`: `k_pack`, `k_set_cdef`, `k_ssim_cells`, `k_ssim_norm`, `k_var16`, `k_sc_decide`, `k_to10` | `__shared__`, `atomicAdd`, 标量 | `groupshared`, `InterlockedAdd` | 直接映射 |
| `k_misc.cu`: `k_sc_count` | **20 KB `__shared__`**（`hist[8][256]`+`last[8][256]`+`v`+`dil`，`k_misc.cu:216-217`），`warp` 归约 | `groupshared` 20 KB（**< 32 KB，OK**） | 屏幕内容检测（libaom 的 few-colour 规则） |
| `k_misc.cu`: `k_rz_v`, `k_rz_h` | `__ldg`, 2D grid | SRV + `[numthreads(128,1,1)]` | Lanczos resize，纯 DSP |
| `k_imageops.cu`: `k_trim_measure`, `k_gray`, `k_tone_range`, `k_tone` | `atomicAdd`, 标量 | `InterlockedAdd` | 直接映射 |
| `k_recon_order.cu`: `k_recon_order` | **48 KB 动态 `extern __shared__`**，手写 O(n²) 排名 | `groupshared` **超 32 KB 上限** → 需改 32 KB 分块或全局内存 | 🟠 **实际上要改**，见 §6.4。但算法简单，不影响正确性 |
| `k_pal.cu`: `k_pal_an` | `__launch_bounds__(32)`，warp 级 `__shfl_sync`/`__ballot_sync`（`pal_dev.cuh:38-41`） | `[numthreads(32,1,1)]` + `WaveActiveBallot` | 一 warp 一 block，只用全 warp ballot |
| `k_lossless.cu`: `k_ll_cost`, `k_ll_shape`, `k_ll_decide`, `k_ll_coeffs` | `__ballot_sync`/`__shfl_sync`/`__shfl_xor_sync` 全 warp、`__shared__` | `WaveActiveBallot`/`WaveReadLaneAt`/`WaveActiveSum`，`groupshared` | 全 warp 归约 → 直接映射 |
| `av1core/src/gpu_postfilter.cu`: `k_mark`, `k_deblock`, `k_cdef_dir`, `k_cdef` | `__shared__`（`k_cdef` 15–28 KB）、`__launch_bounds__(256)` | `groupshared` + `[numthreads(256)]` | `k_cdef` **4:4:4 时 28.22 KB < 32 KB**，勉强 OK（见 §6.4） |
| `av1f/src/varboost.cu`: `k_vb_luts`, `k_sb_stats`, `k_sb_round` | `__shared__`, `__launch_bounds__(256)` | `groupshared` | 直接映射 |
| `av1f/src/lfsearch.cu`: `k_sse`, `k_wmap`, `k_wnorm`, `k_lf_tiles2`, `k_lf_tiles_1p`, `k_cdef_idx_norm`, `k_cdef_sse`, `k_cdef_sse_t`, `k_cdef_sse_t10` | `__shfl_xor_sync` 全 warp 归约（**7 处**，都是 `for(o=16;o;o>>=1)` 标准蝶式）、`__shared__` | `WaveActiveSum` / `WaveReadLaneAt` 蝶式；`groupshared` | 🟢 全 warp 蝶式 → `WaveActiveSum` 一一对应。**唯一例外**：`k_wmap` 里的 `atomicAdd(sum, (double)v)`（`lfsearch.cu:152`，全项目仅 2 处 double atomic 之一）在 FL 12_2 无 64-bit float atomic【未核实】→ 需换成定点 uint64 `InterlockedAdd` 或 two-pass 归约 |
| `av1f/src/lfsearch.cu`: `k_cur`, `k_pairs`, `k_argmin`, `k_shift`, `k_assign`, `k_select_small`, `k_prune`, `k_gather_cols`, `k_deblock_lv`, `k_lf_pick`, `k_count_active`, `k_rd_pick`, `k_assign_dev`, `k_finalize` | 极小 kernel（4–52 行），标量 + `atomicAdd`；`k_select_small`/`k_prune` 用 `__launch_bounds__(1024)` | `[numthreads(…)]` + `InterlockedAdd` | 全是小 kernel。**注意 `k_prune`/`k_select_small` 的 1024 线程 CTA** → D3D12 `[numthreads(1024)]` 是合法上限，但 occupancy 会差 |
| `av1core/src/gpu_entropy.cu`: `k_put`, `k_cdf_defaults`, `k_iscan`, `k_blocks`, `k_sbs`, `k_maps`, `k_txctx`, `k_txsym`, `k_sbsym`, `k_palsym`, `k_palblocks`, `k_check_trusted`, `k_pack` | 标量 + `atomicAdd`/`atomicOr`；`k_txsym` 183 行纯标量 | `[numthreads]` + `InterlockedAdd`/`InterlockedOr` | **纯标量符号化，最好的移植候选**。上下文只依赖 DecisionRecord（`:3-4`），无 CDF 依赖 |
| `av1core/src/gpu_entropy.cu`: `k_tiles` | `__ballot_sync` + `__clz` + `__shfl_sync`（warp scan 求 delta-q 前缀） | `WaveActiveBallot` + `firstbit_high`/`WavePrefixCountBits` + `WaveReadLaneAt` | warp 前缀扫描，语义清晰 → 可映射 |

#### 🟠 `needs-wave-rewrite`（约 20 个 kernel）

| 模块 / kernel | 为什么需要重写 |
|---|---|
| **`k_recon.cuh`: `k_recon`**（116 行主体 + 1782 行文件） | 🔴 **R1**：`RcGrp` 用 `bar.sync 2, 64` / `bar.sync 3, 64` 做**半 CTA（64 线程）命名屏障**，让 U/V 两个 chroma final 并发执行（`k_recon.cuh:122-133`）。`rc_half_lanes()`（`rc_eval.cuh:26-29`）用**子集 mask `0xffffu << (lane&16)`** 做半 warp 归约。D3D12 只有整组屏障 + 整 wave 归约 → **必须重构成"一个 group 只做一个 chroma 平面"或"用 groupshared 存中间结果 + 整组屏障"**，代价是串行化。这是**唯一需要改算法结构**的地方 |
| **`k_entropy_win`**（`gpu_entropy.cu:1297`） | 🔴 **R3**：① `__match_any_sync` → `WaveMatch`（AMD 需 wave32【未核实】）② **`__nanosleep` 自旋 + 环形缓冲的 warp 间生产者/消费者**在 D3D12 无等价物，且 D3D12 **不保证 warp 前向进度** → 可能死锁。③ `__threadfence_block` + `volatile` 的 handoff 语义。**必须改成"每 group 一个 tile，A/B/C 串行做"**（失去 `max(A,B1,B2)` 的重叠收益，约损失 2–3× 在该 kernel 上）或"两个 group 交替"（复杂） |
| `k_entropy_warp` / `k_entropy_smem` | 同样依赖 per-warp CDF 状态 + 共享内存；`k_entropy_smem` 用 `AV1G_ENT_TPB=4` tiles/CTA × 12.2 KB = **48.9 KB** → **超 32 KB**。这两个是 A/B 对照用的非默认路径（`g_entropy_mode`），可**不移植** |
| `k_leafprep.cu`: `k_lp_index`, `k_lp_uv`, `k_lp_tx` | 用 `__ballot_sync`+`atomicAdd`+`__popc` 压列表（`k_lp_index`），然后 `k_lp_uv`/`k_lp_tx` **一 warp 一 leaf**。语义可映射，但 `k_lp_tx` 的 `__launch_bounds__(LP_NT,4)` 和整理逻辑依赖 warp 精确对齐 → 需要重写列表消费逻辑 |
| `rc_eval.cuh` 的 `RcLanes<16>` | 半 warp（G=16）归约：`rc_grp_sum`（`rc_eval.cuh:33-43`）用 `v[0]+v[1]` 模拟 xor-16 步，然后 `__shfl_xor_sync(L.m, s, o)` with `o=8,4,2,1` + **mask = `0xffff`**。D3D12 无活动掩码 → 只能靠 `groupshared` 交换或放弃半 warp（用整 warp，减少并行度） |
| `k_recon.cuh` 的 `txb_ctx`（`:204-238`） | 全 warp `__shfl_xor_sync(0xffffffff, f, 16..1)` 做**位域打包计数**（`f` 里塞了 6 个计数域）→ 可映射为 `WaveActiveSum`，但**位域溢出行为**需逐位核对 |

#### 🔴 `needs-serial-rethink`

严格说只有两处**真正的结构性**障碍，但已被上面覆盖：
1. **`k_recon` 的命名屏障**（R1）—— 影响整个 wavefront 的正确性。
2. **`k_entropy_win` 的 warp 间流水线**（R3）—— 影响整个熵编码的吞吐。

其余没有 `needs-serial-rethink` 级别的。**这个代码库没有"必须重写成完全不同算法"的部分**——ARCHITECTURE 是对的，AV1 intra 编码的并行结构本身是好的。

### 4.3 Wave 大小：Wave32 vs Wave64 的系统性影响

**源码事实【源码】**：所有 `__shfl_xor_sync(0xffffffffu, v, o)` 都假定 **32 lane 全活跃**（`dev_common.cuh:78-86` 的 `warp_sum`/`warp_max`/`warp_sumi`）。`rc_half_lanes()` 假定 32 lane 且用 `lane & 16` 分半。

**RDNA3 的行为**：默认 Wave32，可通过 `-waveSize` 或 `[WaveSize(64)]` 设为 64。**移植建议：强制 Wave32**，因为：
- 所有现有逻辑都是 32 lane 语义，Wave32 = 零改动。
- Wave32 在 RDNA 上寄存器压力更低、occupancy 更好。
- 代价：Wave64 能更好利用 LDS 带宽，但这个代码库**不靠 LDS 带宽**。

**【未核实】**：`WaveMatch` 在 AMD 上是否要求 wave32；`WaveActiveBallot` 在 wave64 下返回 `uint4` 的第 0、1 个分量才是低 64 lane。这两点需查 HLSL 文档确认。

---

## 5. 8–10 个最高杠杆技术的排序（针对 12 CU / ~90 GB/s）

排序标准：**在 12 CU RDNA3 iGPU 上，该技术能贡献多少实际加速**。这**与原项目的收益排序完全不同**——因为瓶颈从"延迟/串行链"变成了"算力/带宽"。

### 前提：本机能力边界

| 项目 | Radeon 780M (RDNA3, 12 CU) | L4（参考） | 比值 |
|---|---:|---:|---:|
| CU / SM | **12** | 58 | **1/4.8** |
| FP32 算力（估算 12 CU × 128 lane × 2 FLOP × ~2.4 GHz） | ~7.4 TFLOPS | ~30 TFLOPS | 1/4 |
| 显存带宽 | **~90 GB/s**（LPDDR5-6400, 双通道，共享系统内存） | 300 GB/s | **1/3.3** |
| L2 缓存 | ~6 MB【未核实】 | 48 MB | 1/8 |
| 共享内存/CU | 64 KB LDS | 100 KB | — |
| 并发 CTA 槽位（k_recon, 22.3 KB） | **24** | 232 | **1/9.7** |

### 排序（从高到低）

| # | 技术 | 预期贡献 | 为什么在这个机器上值这么多 | 带宽 / 算力判断 |
|---|---|---|---|---|
| **1** | **`--topdown` + `--prune-41` + `--uv-shortlist` + `--tx-shortlist`**（开环剪枝四件套） | **🔵 最大，1.3–1.5×** | 四项合计在 `base` 上 **+42.9 %**（`RESULTS.md:1037`），且**只增加 0.36 % 文件大小**。**这是纯算法收益，与 GPU 规模无关**——12 CU 上收益会**更**明显，因为算力越稀缺，剪枝越值 | **算力 bound** → 剪枝 1:1 换成速度。**完美移植** |
| **2** | **批处理（`GP_ENCODE_MP` 48 MP + 3–4 encoder）** | **🔵 大，1.3–2×**（相对单图） | 这是 12× 的**地基**。12 CU 上必须有**足够多的图同时在飞**才能填满 24 个 CTA 槽位。`RESULTS.md:135-136` 显示单遍 79 MP 只有 28.1 MP/s（vs 39.2 稳态）——**批越小，填充损失越大**。**12 CU 上要把 batch 从 48 MP 提高**（RAM 31 GB 够，显存是共享的） | **延迟 bound** → 批处理直接补 |
| **3** | **Tile 切分（`--tiles`），但方向要反** | **🟢 中，但可能为负** | ⚠️ **这是最反直觉的一条**。原项目切 tile 从 2×2 到 4×4 在 L4 上 +12 %、在 5090 上 +39 %，**因为大 GPU 的瓶颈是串行链**。但 12 CU 只有 **24 个槽位**，1 MP 图在 4×4 下平均并发 21.3（=89% 利用率）**已经饱和**；12 MP 图更是峰值 192 ≫ 24。**→ 在 12 CU 上，4×4 甚至 2×2 就已经够，再用更细的 tile 只损失压缩率**（4×4 vs 2×2 = +0.58 % BD-rate）。**应该在小图上反而用更粗的 tiling**（1 MP 无 tile 只有 21% 利用率，但那是 24 槽位对 4.9 并发——需要的是更多图，不是更多 tile） | **延迟 bound**。12 CU 上 tile 边际收益趋零 |
| **4** | **k_recon 内部的 tx/uv 搜索剪枝**（luma pass2 21.8% + chroma RD 20.1%） | **🟡 中，1.1–1.3×** | §3.3 显示 **~42% 的 recon 时间是"搜索"**（pass2 + chroma RD）。12 CU 上 recon 占 GPU 时间会从 60% **进一步上升**（因为 analysis 受 L2 限制会更慢）→ 搜索剪枝的相对价值**上升**。**建议在移植时把 `K`/`Krecheck`/`txShortlist` 调得更激进** | **算力 bound** → 1:1 换速度 |
| **5** | **`--small-preset none` / preset 降级（`turbo3`）** | **🟡 中，1.4–2×** | `RESULTS.md:147,149`：`turbo3 --small-preset none` 比 default 快 **1.4×**（459.7/325.4）。这是"减少搜索"的粗暴版本。**12 CU 上如果目标只是"能跑"，直接上 `turbo3`** | **算力 bound** |
| **6** | **熵编码的 tile 级并行**（`k_entropy_win` 的 1 warp/tile） | **🟢 中，但可能成为新瓶颈** | 原设计靠"几百 tile 同时在飞"。12 CU 上 96 线程/CTA × 16 tiles/CTA 的占用 → 并行 tile 数骤降。**且 14.4 KB smem/tile** → 64/14.4 ≈ 4 CTA/CU × 12 = 48 tile 并发（vs L4 的 ~232）。**可能从"重叠掉的 5%"变成"挡路的 20%"** 。**这是移植后必须重新 profile 的第一顺位** | **算力 bound**（算术编码是标量整数） |
| **7** | **Deblock/CDEF 的共享中间量优化**（npri×4 + nsec×16 而非 12×npri×nsec） | **🟢 中，2.4×（在这段内）** | `lfsearch.cu:6-11` 的优化把每像素 `constrain()` 从 192 降到 80 次。但 loop filter 只占 9–25%（`RESULTS.md` 的 batch stats）。**12 CU 上它是带宽 bound**（`LF_BATCH=8` × 27 MB 划痕副本 = **216 MB/图**），90 GB/s 下 = **2.4 ms/图** —— 相对 recon 的 ~68 ms 不算大。**优化仍值得，但不是瓶颈** | **带宽 bound** → 优化计算收益有限，应**减少划痕副本数**（把 `LF_BATCH` 从 8 降到 4） |
| **8** | **`GP_ENCODERS` 并发流 + 高优先级 stream** | **🟢 小，1.04×** | `RESULTS.md:155-156` 实测 3→4 只是 **+4 %**。12 CU 上会更小（因为并发流只在有空隙时有意义，而 12 CU 的槽位本来就少）。**建议保持 2–3 个 encoder**，不要盲目加 | **延迟 bound** |
| **9** | **10-bit 路径** | **🟢 免费** | `RESULTS.md:1240,1244`：10-bit 几乎无代价（+4 % 甚至更快）。整数/float32 计算，无 fp16。**移植时 8-bit 和 10-bit 应该共用一个 kernel 模板**（原项目也是 template `<int BD>`） | 无额外成本 |
| **10** | **`k_recon_order` 的 longest-first 排序** | **🟢 小，但在小 GPU 上可能变大** | 原意是"避免长 SB 拖尾"。12 CU 上每步只有 24 个槽位，**长 SB 拖尾的影响会放大**（一个 207+56×N µs 的 SB 挡住 1/24 的算力）。但 48 KB smem 问题要先解决（§6.4）| **延迟 bound** |

### 明确说"不会在这个规模上奏效"的

| 技术 | 为什么 |
|---|---|
| **`GP_ENCODERS=4`+** | 12 CU 上 4 个流抢 24 个槽位 → 上下文切换开销 > 收益。**证据**：`RESULTS.md:155` 在 L4（232 槽位）上才 +4 % |
| **更细的 tiling（8×8）** | 24 槽位早就饱和。**只损失 0.58 %+ BD-rate** |
| **`k_entropy_smem`（4 tiles × 12.2 KB = 48.9 KB）** | 超 D3D12 32 KB 上限，且非默认路径 |
| **persistent kernel 改造** | 原项目**故意**用非持久 grid 让硬件调度器填缝（`k_an_a.cu:74`）。12 CU 上这个策略依然正确（流间填缝比自调度灵活）。**改成 persistent 会失去填缝能力** |
| **多 GPU / 多流并行** | 单 iGPU，无意义 |

---

## 6. 哪些东西只因为 NVIDIA / 大 GPU 才成立

### 6.1 硬性 NVIDIA 依赖（**不可移植，必须替换**）

| 依赖 | 位置 | 影响 | D3D12 替代 |
|---|---|---|---|
| **CUDA runtime / driver** | `CMakeLists.txt:85-101`，全部 `.cu` | 编译即失败 | 全部重写为 HLSL CS |
| **nvJPEG（`NVJPG` 硬件 JPEG 引擎）** | `ingest/src/pipeline.cu:39,240,1051`；`av1gpu.cpp:1012` **`LoadLibraryA` 延迟加载，加载失败直接退出** | 🔴 **本机无 NVJPG**。原项目会自动回退到"CPU 熵解码 + GPU IDCT"（`ingest_api.h:85-86`，`README.md:547-548` `GP_INGEST_DECODER=1` 强制），**所以这条不阻塞功能，只损失 ingest 性能** | 保留 CPU 路径（libjpeg-turbo 熵解码 + GPU IDCT）。780M 无硬件 JPEG 解码器【未核实：RDNA3 是否有 VCN 的 JPEG 引擎——780M 属 Phoenix，有 VCN 4.0，但依赖驱动暴露】 |
| **`__launch_bounds__(nt, minBlocksPerSM)`** | 多处 | 第二参数是**硬性 occupancy 承诺** | 无等价物，只能靠 groupshared/寄存器预算试 |
| **`bar.sync N, threads`** 命名屏障 | `k_recon.cuh:128,129,763-765` | 🔴 见 R1 | **无**。必须重构 |
| **`__nanosleep`** | `gpu_entropy.cu:1324,1356,1394` | 🟠 见 R3 | **无**。且 D3D12 不保证 warp 前向进度 |
| **`__match_any_sync`** | `gpu_entropy.cu:1333` | 🟠 → `WaveMatch`，AMD 上受 wave 大小限制【未核实】 | `WaveMatch` |
| **`cub::DeviceScan::ExclusiveSum`** | `gpu_entropy.cu:1800,1815,1822` | 🟠 无直接等价 | 手写两趟 scan |
| **`atomicAdd(double*)`** | **仅 2 处**：`lfsearch.cu:152`（`k_wmap`）、`k_misc.cu:168`（`k_ssim_cells`） | 🟠 D3D12 FL 12_2 **无 64-bit float atomic**【未核实】 | `InterlockedAdd` on uint64（定点缩放）或 two-pass 归约 |
| **`CUDA_DEVICE_MAX_CONNECTIONS=32`** | `av1gpu.cpp:1019-1026` | 纯 CUDA 调优参数 | 无意义（D3D12 有 queue 概念但语义不同） |

### 6.2 "大 GPU 才成立"的假设（**不阻塞功能，但性能模型失效**）

| 假设 | 证据 | 12 CU 上的后果 | 应对 |
|---|---|---|---|
| **58–170 SM、232–680 个 CTA 槽位** | `RESULTS.md:120`（L4: 58 SM）、`:1220`（5090: 170 SM） | 12 CU → **24 个 k_recon 槽位**（1/9.7）。所有"靠并发隐藏延迟"的假设失效 | 提高 batch MP（48 → 100+），减少 tiling |
| **`GP_ENCODERS=3~4` 足够的并发流** | `batch.cpp:552` | 12 CU 上流太多反而伤 | 降到 2 |
| **~1 GB 显存 / 48 MP batch**（`README.md:546`） | 每 MP ≈ 21 MB | 780M 是**共享内存**（dxdiag: 512 MB dedicated + 16 GB shared）。31 GB 系统 RAM 够，但**带宽被 CPU 共享** | 可维持 48 MP，甚至提高；但要监控 |
| **lossless: 1 GB/MP**（`av1gpu.cpp:88`） | 极端内存需求 | 48 MP lossless = **48 GB** → 本机做不到 | lossless batch 降到 ~10 MP |
| **大 L2（L4: 48 MB）** | analysis 反复读边缘 | 12 CU 的 L2 小一个数量级【未核实具体值】→ **analysis 带宽放大** | 考虑 LDS 缓存边缘，或降低 shape 覆盖率 |
| **300 GB/s 显存带宽**（L4） | `results` 未直接给，但 L4 是 GDDR6 | **90 GB/s** → 1/3.3 | loop filter 的划痕副本（216 MB/图）要减 |
| **`k_recon` 只占 5–12% CTA-cycle**（`RESULTS.md:1228`） | 大 GPU 上 recon 算力大量闲置 | 12 CU 上 recon 会**变成真瓶颈**（53–60% 已经很高，再加算力稀缺） | recon 内部的搜索剪枝要更激进 |
| **重建宽带 `warp` 级并行**（一个 SB 4 warp） | `k_recon.cuh:1` | 24 槽位 × 4 warp = 96 warp 在飞；12 CU 有 12×(64/32)=24 个 wave32 槽位/CU × ... 实际受限 | 保持 4 warp/CTA，但 **`bar.sync 2,64` 的重构会让 U/V 串行 → CTA 时间 +~10%** |

### 6.3 12 CU 上必须重新设计的部分（具体建议）

| 设计点 | 原设计 | 12 CU 上的改法 | 依据 |
|---|---|---|---|
| **batch 大小** | 48 MP | **96–128 MP**（RAM 够），或至少 `GP_ENCODE_MP=64` | 24 槽位需要更多 SB 填 |
| **`GP_ENCODERS`** | 3 | **2**（或 3） | `RESULTS.md:155` 4 只 +4 % |
| **default tiling** | 4×4（≥2 MP） | **2×2**（≥2 MP），小图 1×1 | §2.3 推算：24 槽位下 4×4 过饱和 |
| **`k_recon` CTA 结构** | 4 warp，U/V 用命名屏障并发 | **4 warp，U/V 串行**（或 8 warp = 2 SB/CTA 共享屏障） | R1 无解 → 串行化 |
| **`k_entropy_win`** | 3 warp/tile 流水 | **1 warp/tile 串行 A→B**，或 **2 warp（A | B）** | R3 无等价物 |
| **`k_recon_order`** | 48 KB smem | **32 KB 分两块**，或改全局内存基数排序 | D3D12 32 KB 上限 |
| **`k_entropy_smem`** | 48.9 KB | **不移植**（非默认路径） | 超限 |
| **`LF_BATCH`** | 8 | **4** | 带宽 1/3.3 |
| **preset 默认** | `turbo`（≥1 MP）/ `base`（<1 MP） | **`turbo3`** | 12 CU 算力只有 1/4 |
| **搜索参数** | `K=4, Krecheck=2, uvK=3, txShortlist=4` | **`K=2~3, Krecheck=1, uvShortlist=2, txShortlist=2`** | recon 搜索占 42% |

### 6.4 D3D12 共享内存 32 KB 上限的精确冲击

**规范事实**：D3D12 保证 `D3D12_CS_TGSM_REGISTER_COUNT`，TGSM 上限 **32 KB/group**（`D3D12_CS_TGSM_REGISTER_COUNT` = 8192 × 4 B）。更大的需查 `D3D12_FEATURE_D3D12_OPTIONS` 的 `MaxComputeSharedMemorySize`（**AMD RDNA 通常暴露 64 KB**【未核实】）。

**逐 kernel 核算【源码/推算】**：

| Kernel | 共享内存 | 状态 |
|---|---:|---|
| `k_recon` (8-bit 4:2:0) | **22.34 KB** | ✅ OK（<32）|
| `k_recon` (10-bit) | **24.53 KB** | ✅ OK（<32）|
| `k_cdef` (4:2:0) | 15.22 KB | ✅ OK |
| `k_cdef` (4:4:4) | **28.22 KB** | ⚠️ 勉强（<32 但余量 3.8 KB）|
| `kWinSmem`（entropy） | **14.36 KB** | ✅ OK |
| `k_sc_count` | 20.00 KB | ✅ OK |
| `k_entropy_smem` | **48.9 KB**（4×12.2） | ❌ 超限（非默认路径，**不移植**）|
| `k_recon_order` | **48.0 KB**（2×6144×4） | ❌ **超限，必须改** |
| `k_analysis<64,64>` | 9.13 KB/warp × NW=1 = 9.13 KB | ✅ OK |
| `k_analysis<32,32>` | 3.91 KB/warp × 4 = **15.6 KB** | ✅ OK |
| `k_lf_tiles2`/`k_lf_tiles_1p` | 边缘表在 `__shared__`（`LF_E0=704, LF_E1=576` / `LF1_E0=400, LF1_E1=320`） | 【未核实】精确字节数需在 CUDA 上 `cudaFuncGetAttributes` 确认；按边缘表规模推算应在 32 KB 以内，但余量不大。**移植前先测** |

**`k_recon_order` 的解法**（成本最低）：
- 原：`n = maxSeg ≤ 6144`，`2 × 6144 × 4 = 48 KB`
- 改：**只排前 4096 个**（32 KB）—— 超过就保留列表顺序（原代码已有 `if (n < 2 || n > RC_ORDER_MAX) return;` 的降级路径，`:17`）。**实际 wavefront 每步的 SB 数远小于 4096**（§2.3：12 MP 图 4×4 tiling 每步平均 76 个），所以**这个降级路径在 12 CU 上永远不会触发**。
- **结论：`k_recon_order` 的 smem 问题实际上是非问题。** 只需把 `RC_ORDER_MAX` 从 6144 改成 4096。

### 6.5 其他 Windows/D3D12 特有事项

| 事项 | 说明 |
|---|---|
| **工具链** | ✅ 本机有 `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\fxc.exe`（SM 5.1）和 **`dxc.exe`（SM 6.x，必需 Wave intrinsics）**。MSVC 14.44 + BuildTools 已装 |
| **Wave intrinsics 要求** | `WaveReadLaneAt`/`WaveActiveBallot`/`WavePrefixCountBits`/`WaveMatch` 需 **SM 6.0+**；`WaveMatch` 需 **SM 6.5+**。本机 dxdiag 报 **Feature Levels 12_2** → **SM 6.7，全部可用** |
| **无「kernel 直接输出到 CPU 可读内存」** | D3D12 需 readback heap + fence，比 CUDA `cudaMemcpyAsync` 到 pinned 更啰嗦。原项目的 `pinned.h`（97 行）要重写 |
| **无 stream priority 的等价物** | D3D12 有 `ID3D12CommandQueue` priority（`D3D12_COMMAND_QUEUE_PRIORITY_HIGH`），但与 CUDA stream priority 的抢占语义不同【未核实】 |
| **`GP_CHECK_TRUSTED`** | 开发期自检（`gpu_entropy.cu:250` `k_check_trusted`），移植时**保留**——它是验证"trusted records 与 derived records 一致"的关键，能抓移植 bug |
| **`D3D12` 的 `groupshared` 无动态大小** | CUDA 的 `extern __shared__` + launch 时指定字节数（`k_entropy_win<<<..., kWinSmem>>>`）**没有直接等价**。HLSL 只能声明固定大小的 `groupshared` 数组，多实例化几个 variant 或按最大值声明 |
| **无 `__nanosleep` → 死锁风险** | 🔴 **最危险的一条**。D3D12 的 compute 不保证同一 group 内所有 wave 都获得调度（虽然实践中 AMD 硬件会），`k_entropy_win` 的 warp 0 等 warp 1 消费、warp 1 等 warp 0 生产的模式**理论上可死锁**。移植时必须改成**串行**或**用 `GroupMemoryBarrierWithGroupSync` 加双缓冲**（但那要求所有 warp 同步到达，等于放弃重叠） |

---

## 7. 移植路线建议（分阶段，带验收标准）

不建议一次全移植。按"能验证的增量"切：

| 阶段 | 内容 | 验收标准 | 风险 |
|---|---|---|---|
| **P0** | 只移植 **`k_dp` + `k_pack` + 熵编码符号化（`k_txsym`/`k_sbsym`/`k_maps`/`k_txctx`）+ CPU 版 recon** | 对同一 DecisionRecord 产出**与 av1core CPU writer 字节相同的 AV1 bitstream** | 🟢 低。这些是纯标量 kernel，最好验证 |
| **P1** | 移植 **`k_analysis`**（`direct-hlsl`，全 warp 归约） | 与 CPU 参考实现的 `GpBlockRes`（J / cand / ncand / tx）**逐值相同** | 🟢 低。用 `tests/gpu_dsp_test.cu` 的思路做对照 |
| **P2** | 移植 **`k_recon`，但先串行化 U/V**（弃用 `bar.sync 2,64`） | 重建结果 **bit-exact**（`tests/decoder_gate.py` 的 dav1d/aomdec 双解码门禁） | 🟠 中。**核心难点**。先求对，再求快 |
| **P3** | 移植 **`k_entropy_win`，单 warp 串行 A→B**（弃用 `__nanosleep` 流水） | 熵编码输出**字节相同**；测出该 kernel 的实际耗时 | 🟠 中。会慢 2–3×，但先保正确 |
| **P4** | 移植 **deblock/CDEF 搜索**（`lfsearch.cu` 23 个 kernel） | 滤波后重建与参考**逐像素相同**（`gpu_postfilter_test.cu` 的门禁） | 🟢 低。小 kernel 多但没有怪构造 |
| **P5** | 移植 **ingest**（CPU 熵解码 + GPU IDCT） | 解码平面与 libjpeg-turbo 参考**逐像素相同** | 🟢 低。`idct_kernel` 是 libjpeg 的直接翻译 |
| **P6** | 性能调优：batch 大小、tiling 方向、preset、`LF_BATCH`、搜索参数 | 在 12 CU 上达到 **libaom speed 6 的 1.5–3×**（见下） | 🟠 中 |

### 期望性能（12 CU，诚实估计）

**【推算】**，基于 §3.4 与 §5：

```
L4 (58 SM, 300 GB/s) 上 av1gpu = 325 MP/s（q60，size range）
780M (12 CU, 90 GB/s) 相对 L4：
  - 算力比 ≈ 1/4（12 CU vs 58 SM，且 RDNA3 CU 与 Ada SM 单精度比接近）
  - 带宽比 ≈ 1/3.3
  - 并发槽位比 ≈ 1/9.7（24 vs 232）→ 串行链/延迟惩罚更重
→ 保守估计 325 × (1/4) × 0.6（批处理补一点延迟）≈ 48 MP/s
→ 乐观估计 325 × (1/4.8) ≈ 68 MP/s
```

**结论**：**12 CU 上大约 40–65 MP/s**，即 **libaom speed 6（28.8 MP/s）的 1.4–2.3×**，**libaom speed 9 的 0.25–0.35×**。

**这远不是 12×。** 原项目的 12× 是"58 SM + 300 GB/s 的服务器 GPU 对 16 核 CPU"的比值；780M 是"12 CU + 90 GB/s 的共享带宽 iGPU 对 8 核 16 线程 CPU"，**GPU/CPU 比值完全不同**。这是移植决策前最该认清的一件事。

> 若要复现 12× 级别的比值，需要 **~40+ CU 且独立显存的 AMD GPU**（如 RX 7600 / 7800 XT 级别）。780M 适合做**功能验证与算法移植**，不适合追求吞吐对标。

---

## 8. 关键文件与行号速查

| 主题 | 文件:行 |
|---|---|
| 流水线总览 | `docs/ARCHITECTURE.md:7-11`, `:13-14` |
| 批处理参数 | `encoder/src/batch.cpp:460`（`GP_ENCODE_MP=48`）, `:461`（`GP_ENCODE_IMGS=192`）, `:552`（`GP_ENCODERS=3`）, `:545`（队列深度 3）, `:555` |
| wavefront 构造 | `encoder/src/pipeline.cpp:703-753`（step 表）, `:823-827`（逐步 launch） |
| wavefront 公式 | `pipeline.cpp:705-706`（`step = col + 2*row`）；`k_recon.cuh:1-3` |
| k_recon launch | `encoder/src/k_recon.cu:39-40`（`<<<n420, RC_NT, 0, st>>>`，`RC_NT=128`） |
| k_recon 命名屏障 | `k_recon.cuh:122-133`（`RcGrp`）, `:763-765`（`bar.sync`） |
| k_recon shared | `k_recon.cuh:59-63`（`RcUnion`）, `:81-119`（`RcShared`） |
| 半 warp 归约 | `encoder/src/rc_eval.cuh:18-49`（`RcLanes<16>`, `rc_grp_sum`） |
| DP：一线程/SB | `encoder/src/k_dp.cuh:1`, launch `k_misc.cu:459-460` |
| analysis：一 warp/block | `encoder/src/k_analysis.cuh:1`, `:521`（grid-stride）, `:483-497`（launch bounds 表） |
| 非持久 grid 的理由 | `k_an_a.cu:74`, `k_an_b.cu:19`, `k_an_c.cu:15`, `k_an_d.cu:18`, `k_an_uv.cu:12` |
| SATD 筛选 + top-K | `k_analysis.cuh:45-63`（Hadamard）, `:594-620`（筛选） |
| 熵编码符号化无 CDF 依赖 | `av1core/src/gpu_entropy.cu:3-4` |
| 窗口化 warp 熵编码 | `gpu_entropy.cu:1277-1291`（设计）, `:1297`（kernel）, `:1324,1356,1394`（`__nanosleep`）, `:1333`（`__match_any_sync`） |
| Rc64 区间编码器 | `gpu_entropy.cu:1013-1064` |
| CUB scan | `gpu_entropy.cu:1800,1815,1822` |
| CDF 大小 | `av1core/include/av1g/cdfctx.h:12-88`（54 数组，6256 uint16 = 12,512 B） |
| CDEF 共享中间量优化 | `av1f/src/lfsearch.cu:6-11` |
| `k_recon_order` 48 KB | `encoder/src/k_recon_order.cu:12,35`；per-SB 成本 `:4`（207 µs + 56 µs/block） |
| 4×4 tiling 收益/代价 | `README.md:526-538` |
| 剪枝四件套收益 | `RESULTS.md:1032-1041` |
| 各阶段耗时表 | `bench/results/aws-g6-l4-v0130/logs/speed/core.jsonl` |
| recon 9 相位 | `encoder/src/pipeline.cpp:1093-1094`；实测 `bench/results/aws-g6-l4/logs/*--prof.log` |
| 速度主表 | `RESULTS.md:142-151` |
| nvJPEG 延迟加载 | `encoder/apps/av1gpu.cpp:1010-1016` |
| CPU 解码回退 | `ingest/include/ingest_api.h:85-87`；`README.md:547-548` |
| CUDA 架构列表 | `CMakeLists.txt:85`（`75;80;86;89;90;100;120`，**无 AMD 任何架构**） |
| 许可证 | `LICENSE:1-3`（BSD-2-Clause, © 2026 maddog107 and contributors） |

---

## 9. 明确未核实 / 无法验证的清单

| 项 | 为什么无法核实 |
|---|---|
| `--topdown` / `--prune-41` 的**精确剪枝率** | 需要 `GP_DEBUG_STAGES=1` 在 CUDA 机器上跑（`pipeline.cpp:790-800`）。仓库内无此日志 |
| `k_recon` 在 12 CU 上的**实际耗时** | 需要可运行的移植版本 |
| **RDNA3 L2 大小 / 780M 实测带宽** | 无本地 GPU 计数器工具，web_search 不可用 |
| **`WaveMatch` 在 AMD 上是否限 wave32** | HLSL 文档需联网，web_search 不可用 |
| **D3D12 在 AMD 上的 TGSM 实际上限** | 需 `DxDiag`/`dxcapsviewer` 查 `MaxComputeSharedMemorySize`（本机有 `dxcapsviewer.exe`，但需交互式 GUI） |
| **`atomicAdd(double)` 在 FL 12_2 是否支持** | 同上 |
| **780M 是否有可用 VCN JPEG 引擎** | 需驱动/API 探测 |
| av1gpu 的 GitHub issue/discussion（如 `#18`, `#56`, `#75`） | 联网不可用。本文只引用仓库内已记录的引用文字 |
| 原项目在 **AMD GPU 上任何形式的实测** | 仓库 `bench/results/` 全部是 NVIDIA（L4 / RTX PRO 2000 / RTX 5090 / g6 / g7）。**av1gpu 从未在 AMD 上跑过** |

---

*本文由源码静态分析生成。仓库 commit `00985f45`，逐行引用可复现。所有性能数字均标注来源等级；【推算】与【未核实】项不应作为决策依据。*
