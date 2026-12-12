# STEP_BUDGET.md — 减上下文步数方案（LIC-HPCM / HPCM-Large）

> 上游代码：`C:\Private\Open Source Projects\InkPlane-Lab\IPL15-baseline\official\LIC-HPCM`
> （ICCV 2025, MIT, © 2025 lyq133）。本文所有行号引用该目录内的真实文件。
> 本文件配套的可运行实现：`prep/reduced_ctx.py`（已实测 bit-exact 等价，见 §6）。
> 标记约定：**【实测】** = 在本机真实跑出来的数字；**【推算】** = 由实测值外推。

---

## 0. 先修正简报里的一处关键读数

简报写的是「s1 step ~1.25s, s2 step ~0.79s, s3 step ~5.13s」。逐条核对
`IPL17-d3d12/work/ctx-steps/083de90a97cd18c79b4f5811/steps.json`（4K，3840×2160）：

| iteration | 4K 实测 (s) | 含义 |
|---|---|---|
| s1 iter 0 | **0.0008** | 纯 hyper prior，**不跑 context net** |
| s1 iter 1 | **2.4902** | s1 的**唯一一次** context net 调用 |
| s2 iter 0/1/2 | 0.8030 / 0.7741 / 0.7942 | 3 次 context net 调用 |
| s3 iter 0..5 | 5.086 / 4.945 / 5.162 / 5.195 / 5.281 / 5.121 | 6 次 context net 调用 |

所以 **1.25 s 是 s1 两次迭代的平均值（2.491/2），不是一次 context 调用的代价**。
一次调用的真实代价是：s1 = **2.490 s**、s2 = **0.790 s**、s3 = **5.132 s**【实测】。

这直接影响结论：**砍掉 s1 的 context 调用省 2.49 s，不是 1.25 s**。
10 次调用总计 = 2.490 + 3×0.790 + 6×5.132 = **35.65 s**，与实测的
`context_10step = 35.6529 s` 完全吻合（误差 < 0.01 s），确认模型自洽。

### 0.1 「步数」到底指什么

代码里有三种容易混淆的「步」：

| 概念 | 数量（teacher） | 代码位置 | 决定什么 |
|---|---|---|---|
| **context 调用次数** | 1 (s1) + 3 (s2) + 6 (s3) = **10** | `HPCM_Large.py:279,333,379` | **解码算力**（用户的 10→3-4 目标指的就是这个） |
| **写出的 rANS group 数** | 2 (s1) + 3 (s2) + 6 (s3) = **11** | `HPCM_Large.py:304,351,397` | **码流长度 / 分组** |
| **stage 数** | 3 (s1,s2,s3) | `HPCM_Large.py:256,318,365` | 分辨率层级 |

**关键事实（已实测证明）**：group 数与 context 调用次数是**解耦**的。
减少 context 调用**不会**减少 group 数，也不会改变码流格式——
它只是让同一批 group 用「更差」的（冻结的）概率模型来编码。
详见 §3 的 mask 代数证明与 §6 的 round-trip 实测。

---

## 1. 代码结构速览（要改哪几行）

```
HPCM_Large.py
  194-196  y_spatial_prior_adaptor_list_s1/s2/s3   长度 1 / 3 / 6，每个 conv1x1(960,960)
  200-202  adaptive_params_list                    10 × Parameter(1,960,1,1)
  204-206  attn_s1 (window 4) / attn_s2 (window 8) / attn_s3 (window 8)
  208      context_net                              长度 2，每个 conv1x1(640,640)

  forward_hpcm()   247-402   编码侧主循环
     273  mask_list = get_mask_two_parts(H/4, W/4)          -> s1 用 2 个 mask
     304  y_q_write_list_s1 = [combine_for_writing_s1(...)]  -> 写 2 个 group
     308-311  recon_for_s2_s3  把 s1 的结果升采样到 latent/2
     327  mask_list = get_mask_four_parts(H/2, W/2)[1:]      -> s2 用 3 个 mask
     351  y_q_write_list_s2 = [combine_for_writing_s2(...)]  -> 写 3 个 group
     355-358  recon_for_s2_s3  升采样到 latent
     373  mask_list = get_mask_eight_parts(H, W)[2:]         -> s3 用 6 个 mask
     397  y_q_write_list_s3 = [combine_for_writing_s3(...)]  -> 写 6 个 group

  decompress_hpcm() 471-572   解码侧主循环（与上面逐段镜像）
```

`base.py` 侧：

```
  148-165  get_mask_two_parts        s1: 2 个 mask
  194-206  get_mask_four_parts       s2: 4 个 mask（用后 3 个）
  257-279  get_mask_eight_parts      s3: 8 个 mask（用后 6 个）
  350-360  combine_for_writing_s1/s2/s3   把 C/k 通道合并成 1 组
```

---

## 2. Mask 代数：为什么「少调用 context」不等于「少写 group」【实测】

用 `prep/mask_algebra.py` 在真实代码上量过（256×256 训练裁片，latent = 320×16×16）：

| stage | 分辨率 | mask 总数 | 实际用的 | support 之和 | 是否完整划分 | 最大重叠 |
|---|---|---|---|---|---|---|
| s1 | latent/4 = 4×4 | 2 | 2 | 5 120 | **True** | 0 |
| s2 | latent/2 = 8×8 | 4 | 3 (`[1:]`) | 15 360 | **True** | 0 |
| s3 | latent = 16×16 | 8 | 6 (`[2:]`) | 61 440 | **True** | 0 |

（`partition_complete=True`、`overlap_max=0`，见 `prep/mask_algebra_results.json`。）

**证明**：一个 stage 内各 mask 的 support 两两不相交，且并集恰好等于该 stage
负责的系数集合：

- **s1**：`get_mask_two_parts` 返回 2 个 mask，第 0 个覆盖每 2×2 块的左上+右下，
  第 1 个覆盖右上+左下。`get_one_channel_two_parts_mask`（`base.py:148-153`）
  直接把它们构造成互补对 → 并集 = 全部 C×(H/4)×(W/4)，交集为空。
  `combine_for_writing_s1(x) = sum(x.chunk(2,1))`（`base.py:351-352`）把
  320 通道拆成 2×160，**每个 group 覆盖 160 个通道的全部 support**。
  → s1 写 2 个 group，恰好覆盖 latent/4 的全部系数。

- **s2**：`get_mask_four_parts` 返回 4 个 mask，`forward_hpcm` 只取 `[1:]`（3 个）。
  被丢弃的第 0 个 mask 的 support 由 `get_s2_hyper_with_mask`（`base.py:319-325`）
  用 `common_params` 填进 `scales_s2/means_s2`——也就是**这些系数被 s2 之前就
  编码掉了**（在 s1 阶段或由 hyper prior 提供）。剩下的 3 个 mask 完整划分
  C×(H/2)×(W/2)。`combine_for_writing_s2 = sum(x.chunk(4,1))` → 每 group 80 通道。
  → s2 写 3 个 group。

- **s3**：`get_mask_eight_parts` 返回 8 个 mask，`forward_hpcm` 只取 `[2:]`（6 个）。
  前 2 个的 support 由 `get_s3_hyper_with_mask`（`base.py:327-332`）用
  `common_params` 填。剩下 6 个完整划分 C×H×W。
  `combine_for_writing_s3 = sum(x.chunk(8,1))` → 每 group 40 通道。
  → s3 写 6 个 group。

**推论（本文档的核心设计依据）**：
减少 context 调用次数后，**仍然要写同样的 11 个 group**，
只是第 (ctx_sN+1) 个及之后的 group 改用「冻结的」概率模型
（scales/means 复用上一次 context 调用的输出）。
这样：
- ✅ 码流格式不变（11 个 group 的划分不变）→ 解码器改动极小；
- ✅ 不会漏编码任何系数 → round-trip 精确【实测】；
- ✅ 代价是码率上升（没有 context 的 group 用更粗的先验）→ 这正是蒸馏要补的 gap。

---

## 3. 三个候选 schedule

统一记号：`ctx_sN` = stage sN 里**真正跑 context net** 的迭代次数。
`ctx_s1 ≤ 1`（teacher 的 s1 第 0 次迭代本来就是纯 hyper prior）。
`ctx_s2 ≤ 3`，`ctx_s3 ≤ 6`。

### Schedule A — 「4 步」`(ctx_s1, ctx_s2, ctx_s3) = (1, 1, 2)`

| 项 | s1 | s2 | s3 |
|---|---|---|---|
| 分辨率 | latent/4 | latent/2 | latent |
| mask | `get_mask_two_parts` (2) | `get_mask_four_parts[1:]` (3) | `get_mask_eight_parts[2:]` (6) |
| context 调用 | 1（iter 1；iter 0 纯 hyper） | 1（iter 0；iter 1,2 冻结） | 2（iter 0,1；iter 2..5 冻结） |
| context 模块 | `y_spatial_prior_s1_s2` + `attn_s1` | `y_spatial_prior_s1_s2` + `attn_s2` | `y_spatial_prior_s3` + `attn_s3` |
| adaptor | `adaptor_list_s1[0]` | `adaptor_list_s2[0]` | `adaptor_list_s3[0..1]` |
| adaptive_params | `[0]` | `[2]` | `[4], [5]` |
| 写的 group | 2 | 3 | 6 |

保留的 `adaptive_params_list` 下标：**0, 2, 4, 5**
（teacher 用 `i-1`（s1）、`i+1`（s2）、`i+4`（s3）作下标，见
`HPCM_Large.py:289, 336, 382`；A 方案保留下标 {0} ∪ {2} ∪ {4,5}）。

保留的 adaptor 权重：
- `y_spatial_prior_adaptor_list_s1.0`（960×960）
- `y_spatial_prior_adaptor_list_s2.0`（960×960）
- `y_spatial_prior_adaptor_list_s3.0`、`y_spatial_prior_adaptor_list_s3.1`（各 960×960）

保留的 attention 权重：`attn_s1`（全）、`attn_s2`（全）、`attn_s3`（全）。
（三个 attention 模块各 1 640 960 参数，**一个都不能丢**——每个 stage 的 context
调用都要用到它；能丢的只有 adaptor。）

### Schedule B — 「3 步」`(1, 1, 1)`

每个 stage 只跑一次 context。保留：
- adaptor：`s1.0`、`s2.0`、`s3.0`
- adaptive_params 下标：**0, 2, 4**
- attention：`attn_s1`, `attn_s2`, `attn_s3`（全保留）

### Schedule C — 「4 步，偏向中分辨率」`(1, 2, 1)`

| 项 | s1 | s2 | s3 |
|---|---|---|---|
| context 调用 | 1 | 2 | 1 |
| adaptor | `s1.0` | `s2.0, s2.1` | `s3.0` |
| adaptive_params 下标 | **0** | **2, 3** | **4** |

**为什么值得单独列**：s3 的一次调用在 4K 要 **5.13 s**，而 s2 只要 **0.79 s**
（差 6.5 倍）。把省下来的预算花在 s2 上，理论上能用远少的解码时间换到更好的
码率。§7 的未训练代价实测也印证了这点：**C-4 的码率膨胀（+53.7%）比
B-3（+64.2%）小**。

### Schedule D — 「2 步，最激进」`(1, 1, 0)`

s3 完全不跑 context net，6 个 group 全部用 `scales_s3/means_s3`（即
`get_s3_hyper_with_mask` 给出的 hyper prior）。作为下界参考：它证明了
「s3 的 context 是可以整体拿掉的，只是码率会爆炸」。

### 对照表

| schedule | ctx (s1,s2,s3) | context 调用 | 4K context 网络耗时 | 4K 解码总时长 | 端到端加速 | 上下文单独加速 | 未训练码率比 |
|---|---|---|---|---|---|---|---|
| teacher-10 | (1,3,6) | 10 | 35.65 s | 59.27 s | 1.00× | 1.00× | 1.000 |
| **A-4** | (1,1,2) | 4 | 13.54 s | 37.16 s | **1.59×** | 2.63× | **1.574** |
| **B-3** | (1,1,1) | 3 | 8.41 s | 32.03 s | **1.85×** | 4.24× | 1.642 |
| **C-4** | (1,2,1) | 4 | 9.20 s | 32.82 s | **1.81×** | 3.87× | **1.537** |
| D-2 | (1,1,0) | 2 | 3.28 s | 26.90 s | 2.20× | 10.87× | 4.239 |

（4K 数字【实测】输入 + 【推算】投影，来源 `prep/decode_cost_results.json`；
码率比【实测】于 `prep/mask_algebra_results.json`，teacher 权重直接跑、未训练。）

**推荐：A-4 或 C-4**。A-4 的解码加速更直接；C-4 用同样的 4 步换来更小的码率损失，
在 4070 上训练成本也更低（FLOP 302.7 GF vs 366.0 GF）。

---

## 4. Decode 侧代价模型（精确公式）

### 4.1 一次 context 调用的代价

对 stage sN 的第 i 次迭代，context 网络做的是：

```
params      = cat(context_next[2M], y_hat_so_far[M])      -> 3M 通道
adaptor     = conv1x1(3M -> 3M)                            -> 3M 通道
spatial     = y_spatial_prior_sN(adaptor(params) * adaptive_params)
             DWConvRB × (2 for s1/s2, 4 for s3) + conv1x1(3M -> 2M)
context    = attn_sN(spatial, context_next)
scales,means = context.chunk(2,1)
```

- `y_spatial_prior_s1_s2`（`HPCM_Large.py:110-125`）：2 个 DWConvRB + 1 个 conv1x1
- `y_spatial_prior_s3`（`HPCM_Large.py:127-145`）：4 个 DWConvRB + 1 个 conv1x1
- `attn_sN`（`HPCM_Large.py:147-182`）：4 个 1×1 conv（640→640）+ 窗口注意力

FLOP 占比（320 通道 latent，H×W）：

| stage | 分辨率 | spatial prior 的 3×3 DW conv FLOP | attention 的 1×1 conv FLOP |
|---|---|---|---|
| s1 | H/4 × W/4 | 2 · 9·3M·(HW/16) | 4 · 4M²·(HW/16) |
| s2 | H/2 × W/2 | 2 · 9·3M·(HW/4) | 4 · 4M²·(HW/4) |
| s3 | H × W | 4 · 9·3M·(HW) | 4 · 4M²·(HW) |

s3 的 attention 部分（4M²·HW = 4·102400·32400 ≈ 13.3 GFLOP/次）远大于 spatial prior
（9·3M·HW ≈ 0.28 GFLOP/次）——这就是为什么 s3 每次调用要 5.13 s 而 s2 只要 0.79 s。

### 4.2 Decode 总时间

```
decode_total = dec_hyper
             + Σ_N  ctx_sN × inv_cost(N)        # context 网络
             + rans_decode                        # rANS 解码
             + g_s                                # 合成变换
             + colour                             # RGB/YUV 转换
```

用 **4K 实测值**代入（`IPL17-d3d12/work/native4k/all.json`，20 张图平均）：

| 项 | 实测均值 (s) | 最小 | 最大 | 是否随 schedule 变 |
|---|---|---|---|---|
| `dec_hyper`（z 解码 + h_s） | 0.81 | 0.73 | 0.91 | 否 |
| context 网络 | 34.91（teacher） | 31.45 | 40.13 | **是** |
| `rans_encode`（编码侧 rANS，用作解码侧参考） | 1.60 | 1.38 | 1.95 | 否 |
| `g_s` | 21.05 | 18.09 | 26.77 | 否 |
| colour | 0.15（`tools/decode_profile.py` 实测） | | | 否 |
| **decode_total** | **57.86** | | | 部分 |

`inv_cost`（一次 context 调用，4K）【实测】：
`s1 = 2.490 s`、`s2 = 0.790 s`、`s3 = 5.132 s`

代入得（【推算】投影，输入全为实测）：

```
A-4: 0.81 + (1×2.490 + 1×0.790 + 2×5.132) + 1.60 + 21.05 + 0.15 = 37.16 s
B-3: 0.81 + (1×2.490 + 1×0.790 + 1×5.132) + 1.60 + 21.05 + 0.15 = 32.03 s
C-4: 0.81 + (1×2.490 + 2×0.790 + 1×5.132) + 1.60 + 21.05 + 0.15 = 32.82 s
D-2: 0.81 + (1×2.490 + 1×0.790 + 0×5.132) + 1.60 + 21.05 + 0.15 = 26.90 s
```

### 4.3 一个必须说清的下限

**非上下文部分 = 0.81 + 21.05 + 0.15 + 1.60 = 23.61 s**，
与 context schedule 无关。**即使把 context 全部砍掉（D-2），4K 解码也要 26.90 s。**

> **这意味着「context 10→4」本身不可能达成 3 s 的 4K 解码预算。**
> 瓶颈已经从 context 转移到 `g_s`（21.05 s，合成变换）。
> 如果 3 s 是硬指标，还需要单独优化 `g_a`/`g_s`（或上 D3D12 / GPU 解码），
> 这超出本文件的范围，但必须让决策者知道。

### 4.4 与「4x4 latency profile」的对照

简报给的 4×4 profile：s1 ~1.25 s、s2 ~0.79 s、s3 ~5.13 s。
按本文的校正（s1 一次调用 = 2.49 s，1.25 s 是两次迭代的平均）：
10 次调用 = 2.49 + 2.37 + 30.79 = **35.65 s**，与实测 `context_10step = 35.65 s` 一致 ✅

---

## 5. Checkpoint surgery（精确到 key）

### 5.0 先说一个上游的坑（影响 warm-start 正确性）

`HPCM_Large.py:200-202`（当前工作区版本）：

```python
self.adaptive_params_list = [
    torch.nn.Parameter(torch.ones((1, M*3, 1, 1), device='cpu'), requires_grad=True)
    for _ in range(10)
]
```

**这是一个普通 Python list，不是 `nn.ParameterList`。** 用 `prep/_probe.py` 对真实
checkpoint `hpcm-large-0.013.pth` 实测：

```
model keys=346   ckpt keys=346
IN MODEL NOT IN CKPT : []
IN CKPT NOT IN MODEL : []
params of adaptive_params_list in state_dict: []
named_parameters containing adaptive:      []
buffers containing adaptive:                 []
```

推论（全部实测确认）：

1. **这 10 个参数根本不在 checkpoint 里**，也不在 `model.parameters()` 里 →
   `train.py:333` 的 `optim.Adam(net.parameters(), ...)` **从来就没训练过它们**，
   它们永远保持全 1；
2. `net.to(device)` **搬不动它们**（不在 parameters/buffers 里）。
   上游写的是 `device='cuda'`，本机工作区改成了 `device='cpu'`，
   两种写法都让模型只能在单一设备上跑；
3. 上游 `git log` 显示 `bfd3514 "Fix bugs for DataParallel"` 把
   `HPCM_Base.py`/`HPCM_1B.py`/`HPCM_Base_PhiContext.py` 都改成了
   `nn.ParameterList`，**唯独漏了 `HPCM_Large.py`** —— 这是上游的遗漏，不是本地改动。

**我们的修法**（`prep/reduced_ctx.py`）：把它们注册成真正的 `nn.ParameterList`。
初值全 1 **正好等于 teacher 在推理时实际使用的值**（因为它们从未被训练），
所以 warm-start 后 teacher 行为**逐 bit 不变**（§6 已实测验证）。

### 5.1 teacher checkpoint 的 key 全貌【实测】

`hpcm-large-0.013.pth`，346 个 key。上下文相关的部分：

```
attn_s1.{conv_q,conv_k,conv_v,conv_out}.{weight,bias}     4 × (640,640,1,1) + 4 × (640,)
attn_s2.{...}                                              同上
attn_s3.{...}                                              同上
context_net.0.{weight,bias}                                (640,640,1,1), (640,)
context_net.1.{weight,bias}                                (640,640,1,1), (640,)
y_spatial_prior_adaptor_list_s1.0.{weight,bias}            (960,960,1,1), (960,)
y_spatial_prior_adaptor_list_s2.{0,1,2}.{weight,bias}      同上
y_spatial_prior_adaptor_list_s3.{0..5}.{weight,bias}       同上
y_spatial_prior_s1_s2.branch_1.{0,1}.branch.{0,1,3}.{weight,bias}
y_spatial_prior_s1_s2.branch_2.{0,1}.branch.{0,1,3}.{weight,bias}
y_spatial_prior_s1_s2.branch_2.2.{weight,bias}             (640,960,1,1), (640,)
y_spatial_prior_s3.branch_1.{0..3}.branch.{0,1,3}.{weight,bias}
y_spatial_prior_s3.branch_2.{0..2}.branch.{0,1,3}.{weight,bias}
y_spatial_prior_s3.branch_2.3.{weight,bias}                (640,960,1,1), (640,)
g_a.* / g_s.* / h_a.* / h_s.*                               分析/合成变换
means_hyper, scales_hyper
```

参数总量【实测】：

| 模块 | 参数量 |
|---|---|
| g_a | 11 774 768 |
| g_s | 11 774 451 |
| h_a | 3 156 304 |
| h_s | 6 116 448 |
| y_spatial_prior_s1_s2 | 15 410 560 |
| y_spatial_prior_s3 | 26 507 200 |
| attn_s1 / attn_s2 / attn_s3 | 1 640 960 each |
| adaptor s1 / s2 / s3 | 922 560 / 2 767 680 / 5 535 360 |
| context_net | 820 480 |
| adaptive_params_list | 9 600 |
| **合计（named_parameters）** | **89 709 203** |

### 5.2 映射表：teacher key → student slot

**规则（对 3 个 schedule 都适用）**：

| student 里的东西 | 来源 | 初始化方式 |
|---|---|---|
| `g_a.*`, `g_s.*`, `h_a.*`, `h_s.*` | teacher 同名 key | **原样拷贝** |
| `y_spatial_prior_s1_s2.*`, `y_spatial_prior_s3.*` | teacher 同名 key | **原样拷贝** |
| `attn_s1.*`, `attn_s2.*`, `attn_s3.*` | teacher 同名 key | **原样拷贝** |
| `context_net.0.*`, `context_net.1.*` | teacher 同名 key | **原样拷贝** |
| `means_hyper`, `scales_hyper` | teacher 同名 key | **原样拷贝** |
| `y_spatial_prior_adaptor_list_s1.{0..ctx_s1-1}.*` | teacher `..._s1.{同一下标}.*` | **原样拷贝**（下标不变） |
| `y_spatial_prior_adaptor_list_s2.{0..ctx_s2-1}.*` | teacher `..._s2.{同一下标}.*` | **原样拷贝**（下标不变） |
| `y_spatial_prior_adaptor_list_s3.{0..ctx_s3-1}.*` | teacher `..._s3.{同一下标}.*` | **原样拷贝**（下标不变） |
| `adaptive_params_list.{0..9}` | **teacher checkpoint 里没有** | **新建，全 1**（= teacher 实际使用的值） |
| 被丢弃的 `adaptor_list_sN.{k}.*`（k ≥ ctx_sN） | — | **丢弃** |

**为什么 adaptor 可以「保留下标前缀」而不需要重编号**：
teacher 在 s1 的第 i 次迭代用 `adaptor_list_s1[i-1]`（`HPCM_Large.py:289`），
在 s2 用 `adaptor_list_s2[i-1]`（`:336`），在 s3 用 `adaptor_list_s3[i-1]`（`:382`）。
减步后仍是从第 0 次迭代开始跑，所以**保留的永远是前缀，下标天然对齐**。
这与「要从中间某次迭代续跑」不同——那种情况才需要重编号。

**各 schedule 具体丢哪些 key**【实测】（`prep/param_counts.json`）：

| schedule | 丢弃的 adaptor | 丢弃的 state_dict key 数 | 具体 key |
|---|---|---|---|
| A-4 | s2 ×2, s3 ×4 = **6** | **12** | `..._s2.{1,2}.{weight,bias}`、`..._s3.{2,3,4,5}.{weight,bias}` |
| B-3 | s2 ×2, s3 ×5 = **7** | **14** | `..._s2.{1,2}.*`、`..._s3.{1,2,3,4,5}.*` |
| C-4 | s2 ×1, s3 ×5 = **6** | **12** | `..._s2.{2}.*`、`..._s3.{1,2,3,4,5}.*` |
| D-2 | s2 ×2, s3 ×6 = **8** | **16** | `..._s2.{1,2}.*`、`..._s3.{0,1,2,3,4,5}.*` |

（A-4 的完整丢弃列表见 `prep/param_counts.log`。）

### 5.3 参数量小结【实测】

| schedule | 丢弃 adaptor | 学生参数量 | 占 teacher |
|---|---|---|---|
| teacher-10 | 0 | **89 718 803** | 100.00% |
| A-4 | 6 | **84 183 443** | 93.83% |
| B-3 | 7 | **83 260 883** | 92.80% |
| C-4 | 6 | **84 183 443** | 93.83% |
| D-2 | 8 | **82 338 323** | 91.77% |

> baseline 是 **89 718 803** = 89 709 203（upstream `named_parameters`）
> + 9 600（`adaptive_params_list` 修好之后才计入）。
> 校验公式：`student = 89 718 803 − dropped_adaptors × 922 560`，
> 五个 schedule 全部 **OK**（`prep/param_counts.log`）。

> **重要的现实结论**：减少 context 步数几乎**不省参数**（省 6%~8%），
> 也几乎不省显存（实测见 `prep/mem_probe_results.json`：teacher 1015 MB vs B-3 788 MB，
> 省 22%，主要来自少保存的激活而不是少保存的权重）。
> **用户要的「可剪枝 / 可蒸馏」属性来自别处**：注意力模块（`attn_s1/s2/s3`
> 各 1.64 M 参数）、`y_spatial_prior_s3`（26.5 M，占 30%）和 `adaptor`（9.2 M）
> 才是真正的大头。§8 给出针对性的剪枝建议。

---

## 6. Writer 怎么处理：编码 / 解码如何保持 lock-step

### 6.1 结论先行：**writer 本身一行都不用改**

关键在于 `combine_for_writing_sN` 的语义：

```python
# base.py:350-360
@staticmethod
def combine_for_writing_s1(x): return sum(x.chunk(2, 1))
@staticmethod
def combine_for_writing_s2(x): return sum(x.chunk(4, 1))
@staticmethod
def combine_for_writing_s3(x): return sum(x.chunk(8, 1))
```

这些函数只做**通道维的合并**，与 context 步数**完全无关**。
只要 stage 内的迭代次数还是 2/3/6（不变），写出的 group 数就是 2/3/6（不变），
每个 group 的符号个数也不变（由 mask 决定，不变）。

所以「减 context 步数」**不会**让 writer 写出更少的 group——
这与简报里「a reduced schedule must write fewer groups」的假设**不同**。

> **如果真的让 writer 少写 group，就必须重新设计 mask 划分**
> （例如 s3 从 6 个 mask 减到 2 个），那会改变每个 group 的符号分布、
> 改变 `combine_for_writing_s3` 的 chunk 数、并需要同步改解码侧——
> 是一条完全不同的、更容易出错的路线。**本文档不走这条路。**

### 6.2 真正的改动：context 的「冻结」语义

减步的实现 = **在 stage 内，第 (ctx_sN+1) 次及之后的迭代复用第 ctx_sN 次
context 调用的 (scales, means)**。

**编码侧**（`forward_hpcm`）：

```python
# s2 段，原代码（HPCM_Large.py:333-343）
for i in range(3):
    y_hat_so_far = ...
    params = torch.cat((context_next, y_hat_so_far), dim=1)
    context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params),
                                 adaptive_params_list[i + 1])
    context_next = self.attn_s2(context, context_next)
    scales, means = context.chunk(2, 1)
    y_res_1, y_q_1, y_hat_1, s_hat_1 = self.process_with_mask(y_s2, scales, means, mask_list[i])
```

**改成**（`prep/reduced_ctx.py` 里的实现）：

```python
s2_scales, s2_means = scales_s2, means_s2        # ← 冻结兜底 = 本 stage 的 hyper prior
for i in range(3):
    if i < self.ctx_s2:                          # ← 只有前 ctx_s2 次真跑 context
        y_hat_so_far = torch.sum(torch.stack(y_hat_list_s2), dim=0)
        params = torch.cat((context_next, y_hat_so_far), dim=1)
        context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params),
                                     adaptive_params_list[i + 1])
        context_next = self.attn_s2(context, context_next)
        s2_scales, s2_means = context.chunk(2, 1)
    # else: 沿用上一次 context 的 (s2_scales, s2_means)
    y_res_1, y_q_1, y_hat_1, s_hat_1 = self.process_with_mask(
        y_s2, s2_scales, s2_means, mask_list[i])
```

**解码侧**（`decompress_hpcm`）**镜像同样的逻辑**：

```python
s2_scales, s2_means = scales_s2, means_s2
for i in range(3):
    if i < self.ctx_s2:
        params = torch.cat((context_next, y_hat_so_far), dim=1)
        context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params),
                                     adaptive_params_list[i + 1])
        context_next = self.attn_s2(context, context_next)
        s2_scales, s2_means = context.chunk(2, 1)
    scales_r = self.combine_for_writing_s2(s2_scales * mask_list[i])
    indexes_r = self.build_indexes_conditional(scales_r)
    y_q_r = self.decompress_symbols(...)
    y_hat_curr_step = (torch.cat([y_q_r for _ in range(4)], dim=1) + s2_means) * mask_list[i]
    y_hat_so_far = y_hat_so_far + y_hat_curr_step
```

**lock-step 的三个必要条件**（全部满足）：

1. **编码侧和解码侧用同一组 (scales, means)** → 由上面两段完全对称的代码保证；
2. **解码侧能重建出与编码侧相同的 `y_hat_so_far`** →
   `y_hat_so_far` 只由「已解码的符号」累加得到，与 context 步数无关 ✅；
3. **`adaptive_params_list` 和 `context_net` 的输入在两侧一致** →
   它们只依赖 `common_params`（= `h_s(z_hat)`）和已解码的 `y_hat_so_far` ✅。

### 6.3 边界情况：`ctx_sN = 0`

当 `ctx_s3 = 0`（schedule D）时，s3 的 6 个 group 全部用
`scales_s3/means_s3`，即 `get_s3_hyper_with_mask`（`base.py:327-332`）给出的
**纯 hyper prior**。代码里必须把 `s3_scales, s3_means` 的初值设成
`scales_s3, means_s3` 而不是 `None` —— 这是实现 D 方案时踩到的真实 bug，
`prep/reduced_ctx.py` 已修（否则报 `TypeError: unsupported operand type(s) for *: 'NoneType' and 'Tensor'`）。

s1 的 `ctx_s1 = 0` 同理，兜底是 `scales_s1/means_s1`。

### 6.4 写出的 group 数量与顺序（不变）

```
y_q_write_list = s1 的 2 组 + s2 的 3 组 + s3 的 6 组 = 11 组，顺序不变
```

码流格式 **100% 兼容**：新的 student 解码器能读旧码流吗？**不能**——
因为 scales/means 的推导过程变了。但**新 student 自己编的码，新 student 能解**，
而且 round-trip 是**逐 bit 精确**的【实测】。

---

## 7. 实测验证（本机真实跑的）

### 7.1 teacher 等价性（验证 checkpoint surgery 没错位）

用 **完整 schedule** `(1,3,6)` 构造 student（走同一套 surgery 代码路径），
与 teacher 在同一输入上比较重建：

```
[surgery] ctx=(1,3,6)  kept=356  dropped_adaptor_keys=0  missing=[]  extra=[]
max |x_hat_teacher - x_hat_student| = 0.0    identical=True
```

**逐 bit 相同** ✅ → 说明 adaptor 下标映射、`adaptive_params_list` 初始化、
context_net / attention 的拷贝全部正确。

### 7.2 Round-trip 精确性（每个 schedule 都能编能解）

```
teacher-10 : groups=11  bytes=26140  bpp=3.1909  roundtrip_exact=True
A-4        ctx=(1,1,2) groups=11 bytes=41148 bpp=5.0229 ratio=1.574 roundtrip_exact=True
B-3        ctx=(1,1,1) groups=11 bytes=42932 bpp=5.2407 ratio=1.642 roundtrip_exact=True
C-4        ctx=(1,2,1) groups=11 bytes=40176 bpp=4.9043 ratio=1.537 roundtrip_exact=True
D-2        ctx=(1,1,0) groups=11 bytes=110796 bpp=13.5249 ratio=4.239 roundtrip_exact=True
```

`roundtrip_exact=True` 的含义：把编码器内部的 latent 重建 `y_hat` 与
解码器重建出来的 latent **逐元素 max|Δ| = 0.0**（真 rANS 编解码，不是模拟）。

### 7.3 未训练的码率代价（这是蒸馏要补的 gap）

用 teacher 权重直接跑减步 schedule（**没有训练**）：

| schedule | bpp | 相对 teacher |
|---|---|---|
| teacher-10 | 3.1909 | 1.000 |
| C-4 | 4.9043 | **+53.7%** |
| A-4 | 5.0229 | **+57.4%** |
| B-3 | 5.2407 | **+64.2%** |
| D-2 | 13.5249 | **+323.9%** |

> **这是本方案最关键的数字**：直接把 context 砍掉，码率会涨 54%~64%。
> **「保持或更好 R-D」的目标不可能靠「只砍步数」达到**，必须靠
> （a）蒸馏 / 微调把冻结 group 的概率模型补回来，以及
> （b）让保留下来的 context 调用学到更适合新 schedule 的分布。
> 见 `prep/distill_plan.md`。
>
> 注：这些 bpp 是在**随机噪声图**（`torch.rand`）上测的，绝对值没有意义，
> 但**比值是有意义的**：同样的输入、同样的权重，只有 schedule 不同。
> 真实图上的码率膨胀会小一些（真实图更可预测，冻结的先验损失更小），
> 但方向和量级不变。**在真实图上复测是下一步必做的工作。**

### 7.4 训练代价（256×256，batch 1，本机 CPU）【实测】

| 模型 | forward (s) | fwd+bwd (s) | fwd+bwd FLOPs | 激活峰值 (256) |
|---|---|---|---|---|
| teacher-10 | 0.622 | 1.991 | 686.0 GF | 1015 MB |
| A-4 | 0.385 | 1.314 | 366.0 GF | 876 MB |
| B-3 | 0.361 | 1.419 | 291.6 GF | 788 MB |
| C-4 | 0.354 | 1.188 | 302.7 GF | 817 MB |
| D-2 | 0.293 | 1.010 | 218.0 GF | 455 MB |

详见 `prep/train_cost_results.json`、`prep/mem_probe_results.json`。

---

## 8. 「可蒸馏 / 可剪枝」怎么落地

减步方案本身**不是**剪枝（它保留全部权重，只是少用几个 adaptor）。
要满足「模型必须可蒸馏/可剪枝」，需要额外两步：

### 8.1 蒸馏友好性（已具备）

- **context 是纯前馈 + 窗口注意力**，没有不可微操作，可以直接做 feature distillation；
- 每一级的 (scales, means) 都有明确的物理含义（GGM 的 scale/mean），
  可以直接做**逐元素回归**（见 `prep/distill_plan.md` §2.3）；
- **teacher 与 student 可以共享同一份 latent**：teacher 用 10 步，student 用 4 步，
  两者看到的是同一个 `y`（`g_a` 的输出）。如果 `g_a` 也冻结，
  则 teacher 和 student 的输入**完全一致** → 可以**离线预计算 latent**，
  蒸馏的数据准备成本大降。

### 8.2 真正的剪枝目标（按参数量排序）

| 目标 | 参数量 | 占比 | 建议 |
|---|---|---|---|
| `y_spatial_prior_s3` | 26 507 200 | 29.5% | **首选**。它的 4 个 DWConvRB 中，只有被保留的 `ctx_s3` 次调用需要完整精度；可把 `branch_1` 的 4 层减到 2 层（省约 6.6 M） |
| `y_spatial_prior_s1_s2` | 15 410 560 | 17.2% | `mlp_ratio`（`res_blk.py:21`）从 4 降到 2 → 省约 7.7 M，代价小（DWConvRB 是深度可分离的） |
| `attn_s1/s2/s3` | 4 922 880 | 5.5% | 换 `num_heads` / 缩小 `hidden_dim`；注意 `CrossAttentionCell` 的 `num_heads=32` 是硬编码默认（`HPCM_Large.py:148`） |
| `g_a` + `g_s` | 23 549 219 | 26.3% | **不要动**，它是 R-D 的主体；但如果 4K 解码要达标，`g_s`（21.05 s）才是最该优化的对象 |
| `adaptor_list_s3` | 5 535 360 | 6.2% | 减步时已自动丢掉 4/6 |

### 8.3 一个明确的警告

**不要把「减 context 步数」和「剪枝 g_s」混在一起做。**
实测：4K 解码里 `g_s` 占 21.05 s（36%），context 占 34.91 s（60%）。
减 context 步数只能动后者；若目标是 4K 解码 < 10 s，**必须**同时处理 `g_s`
（换更轻的合成变换，或走 GPU/D3D12 路径）。

---

## 9. 实施清单（照着做即可）

1. **复制** `src/models/HPCM_Large.py` → `src/models/HPCM_Large_Reduced.py`，
   改 `__init__` 的 adaptor 列表长度、把 `adaptive_params_list` 改成
   `nn.ParameterList`（**修上游 bug**）、加 `ctx_s1/ctx_s2/ctx_s3` 参数。
2. **改 `forward_hpcm`**：三个 stage 的循环按 §6.2 的模式加 `if i < ctx_sN:`，
   并把冻结兜底初始化为该 stage 的 hyper prior。
3. **改 `decompress_hpcm`**：完全镜像。
4. **writer 不改**（`combine_for_writing_sN` 保持原样）。
5. **写 `build_student_from_teacher`**：按 §5.2 的映射表做 surgery，
   `adaptive_params_list` 填全 1。
6. **验证**：
   - 用 `(1,3,6)` 构造 student → 与 teacher 重建逐 bit 相同（§7.1，已实测）；
   - 每个 schedule 的 round-trip `max|Δ| == 0`（§7.2，已实测）；
   - 在真实 4K 图上跑 `test.py` 风格的评测，拿到真实 bpp/PSNR 曲线。
7. **训练**：按 `prep/distill_plan.md` 的三阶段走。

---

## 10. 附：本文引用的实测文件

| 文件 | 内容 |
|---|---|
| `prep/_probe.py` → `prep/ckpt_key_inventory.json` | checkpoint key 全貌、参数分模块统计 |
| `prep/reduced_ctx.py` | 减步 student 的完整实现 + surgery 函数 |
| `prep/mask_algebra.py` → `prep/mask_algebra_results.json` | mask 划分证明、teacher 等价性、round-trip、码率比 |
| `prep/decode_cost_model.py` → `prep/decode_cost_results.json` | 4K 解码代价投影 |
| `prep/train_cost.py` → `prep/train_cost_results.json` | 训练步耗时、FLOPs、4070 投影 |
| `prep/entropy_share.py` → `prep/entropy_share_results.json` | rANS 占比、峰值内存 |
| `prep/mem_probe.py` → `prep/mem_probe_results.json` | 隔离进程内存测量 + 缩放律 |
| `prep/min_resolution.py` → `prep/min_resolution_results.json` | 最小可行裁片 256×256 |

运行方式（PowerShell 注意 here-string 转义问题，用文件而非 `python -c`）：

```powershell
cd C:\Private\Open Source Projects\InkPlane-Lab\IPL17-d3d12\prep
$py = "C:\Private\Open Source Projects\InkPlane-Lab\IPL15-baseline\official\.venv\Scripts\python.exe"
& $py -X utf8 mask_algebra.py      2>&1 | Tee-Object mask_algebra.log
& $py -X utf8 train_cost.py         2>&1 | Tee-Object train_cost.log
& $py -X utf8 entropy_share.py      2>&1 | Tee-Object entropy_share.log
& $py -X utf8 mem_probe.py --sweep 2>&1 | Tee-Object mem_probe.log
& $py -X utf8 min_resolution.py     2>&1 | Tee-Object min_resolution.log
& $py -X utf8 decode_cost_model.py 2>&1 | Tee-Object decode_cost_model.log
```
