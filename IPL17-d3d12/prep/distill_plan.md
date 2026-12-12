# distill_plan.md — 把 HPCM-Large 蒸馏成减步数 student

> 上游：`C:\Private\Open Source Projects\InkPlane-Lab\IPL15-baseline\official\LIC-HPCM`
> （ICCV 2025 / arXiv:2507.19125，MIT, © 2025 lyq133）。
> 配套：`prep/STEP_BUDGET.md`（schedule 与 checkpoint surgery）、
> `prep/reduced_ctx.py`（可运行实现，已实测 bit-exact 等价）、
> `prep/train_cost.py`（成本模型）。
> 标记：**【实测】** / **【推算】**。

---

## 0. 先纠正简报里的一处前提

简报说「the 3 phases the LIC-HPCM repo itself uses (read `train.py` and `README.md`)」。
**这个前提不成立**：仓库里**没有**三阶段训练流程。

我把仓库和论文都查了：

| 来源 | 事实 |
|---|---|
| `train.py:183-263` `parse_args` | 参数只有 `--model_name / --train_dataset / --test_dataset / --epochs / --lr / --num-workers / --lambda / --batch-size / --patch-size / --aux-learning-rate / --clip_max_norm / --checkpoint` … **没有任何 phase/stage/curriculum 开关** |
| `train.py:313-368` `main` | **单阶段循环**：`for epoch in range(last_epoch, args.epochs)` → `train_one_epoch` → `test_epoch` → 存 checkpoint |
| `train.py:318-323` `lr_scheduler` | **只有学习率分档**：epoch <2750 → 1e-4；<2850 → 3e-5；<2950 → 1e-5；else → 1e-6 |
| `train.py:333` | 单一 `optim.Adam(net.parameters(), lr=1e-4)`，**全参数同一个优化器** |
| `train.py:230-233` | `--aux-learning-rate` **被声明了但从未使用**（grep 全仓库只有这一处） |
| `train.py:262` `--checkpoint` | 声明了但 `main` 里**从未读取**（无法 resume） |
| `git log train.py` | 只有 2 次提交（`6d88b8a Fix AverageMeter`、`d37e2b3 Update`），**从未有过阶段化训练** |
| 论文 §4.1 Training settings | "images are randomly cropped to 256×256 patches with a batch size of 32. The Adam optimizer is used with β1=0.9 and β2=0.999. Our models are optimized with **2 million training steps**. The learning rate is set as 1e-4 initially, and reduced to 2e-5 after 1.6M steps, then to 5e-6 after 1.8M steps, and then to 1e-6 after 1.9M steps." |

**唯一带「阶段」味道的是学习率分档**（论文按 step、代码按 epoch，两者换算：
batch 32 × 1.6 M steps = 50 M image-views；代码 2750 epoch × (N/32) ≈ 对应
1e-4→3e-5 的切换点）。

所以本文档采用的「三阶段」是**我们为蒸馏任务自己设计的**，
但**刻意复用了仓库既有的 LR 分档形状和 λ 语义**，以便和 upstream 对齐。
下文 §3 明确标注每一段哪些是「仓库既有」、哪些是「本次新增」。

---

## 1. 蒸馏的物理前提：teacher 和 student 看同一个 latent

这是整个设计的关键，也是最省算力的一点。

```
x ──g_a──► y ──h_a──► z ──h_s──► params ──HPCM──► (scales, means) ──► 概率模型
                                    │
                                    └──► teacher  (10 次 context 调用)
                                    └──► student ( 3~4 次 context 调用)
```

teacher 和 student **共用 `g_a`**（warm-start 时 `g_a` 从 teacher 拷贝，
且**可以先冻结**），所以：

> **teacher 和 student 看到的是逐 bit 相同的 `y`。**

这带来三个直接好处：

1. **teacher 可以离线预计算**。把 teacher 的
   `(y, z_hat, params, teacher_scales, teacher_means, teacher_x_hat)`
   存成 latent cache，训练时不再跑 teacher forward
   → **蒸馏的 GPU 成本几乎等于普通微调**（§5 的表里，
   teacher forward 只占额外 24% FLOP）。
2. **teacher 的 scales/means 可以作为逐元素回归目标**（§2.3）。
3. **teacher 的重建 `x_hat_T` 可以作为像素级蒸馏目标**（§2.2），
   而且 teacher 的重建**不依赖 student 的任何参数**。

### 1.1 latent cache 的规格（离线预计算）

| 字段 | 形状 | dtype | 说明 |
|---|---|---|---|
| `y` | (320, 16, 16) | fp16 | `g_a(x)`；**冻结 `g_a` 时可复用** |
| `z_res_hat` | (256, 8, 8) | int16 | `round(z - means_hyper)` |
| `params` | (640, 16, 16) | fp16 | `h_s(z_hat)`，= cat(scales_all, means_all) |
| `teacher_scales` | (320, 16, 16) | fp16 | teacher 每步的 scales（11 组） |
| `teacher_means` | (320, 16, 16) | fp16 | teacher 每步的 means（11 组） |
| `teacher_x_hat` | (3, 256, 256) | fp16 | teacher 重建（**可选**，只有像素蒸馏才需要） |
| `teacher_bpp_y` | scalar | fp32 | teacher 的 y 码率（诊断用） |

大小估算（每张 256×256 crop）：
`y` 320×16×16×2B = 164 KB；`params` 328 KB；`teacher_scales/means` 各 164 KB；
`teacher_x_hat` 393 KB → **约 1.2 MB/crop**。

**500 k crop 的 cache = 约 600 GB** → 太大，不能全存。
→ **建议：只缓存 `y` + `params`（492 KB/crop），teacher 的 scales/means 在训练时实时算**
（teacher forward 只占 24% FLOP，见 §5），或者
**按 schedule 只缓存 student 用到的那几步的 teacher scales/means**（A-4 只需 4 组，
B-3 只需 3 组 → 164 KB × 4 = 656 KB/crop）。

---

## 2. 损失设计

### 2.1 主损失（rate + distortion）—— 必须是真实熵模型

沿用仓库的 `RateDistortionLoss`（`train.py:36-59`）：

```python
out["bpp_loss"] = sum(torch.log(likelihoods).sum() / (-log(2) * num_pixels)
                      for likelihoods in output["likelihoods"].values())
out["mse_loss"] = self.mse(output["x_hat"], target)
out["loss"]     = self.lmbda * 255**2 * out["mse_loss"] + out["bpp_loss"]
```

关键点（**不要简化**）：

- **`likelihoods` 必须来自真实的 `GGM` 熵模型**（`entropy_models.py:40-74`），
  不是近似的高斯，也不是「先 round 再算概率」。
  训练时 `y_res` 要加均匀噪声（`base.py:131-135` `add_noise`），
  `z_res` 同理（`HPCM_Large.py:217-224`）—— 这是 STE 训练的标准做法。
- **rate 项必须用 `y` 和 `z` 两路相加**（`output["likelihoods"].values()` 遍历），
  不能只算 y。
- `mse_loss` 的量纲是 `[0,1]` 图像上的 MSE，`lmbda * 255**2` 是把 MSE 换算到
  8-bit 像素尺度。`lmbda` 用 **0.013**（对应 HPCM-Large λ=0.013 的 MSE 模型，
  `README.md:89`）。

### 2.2 蒸馏项 A：像素级重建对齐（teacher reconstruction）

```
L_pix = || x_hat_S - x_hat_T ||²        (per-pixel MSE)
```

- **x_hat_T 是 teacher 在同一张图上的重建**（teacher 用 10 步 context）。
- 这个项让 student 的 `g_s` 输出「向 teacher 的重建靠拢」，
  即使 student 的 latent 分布和 teacher 不同。
- **权重**：`w_pix`，建议初期小（0.1 ~ 0.3，相对主 loss 的量级）。

**注意一个陷阱**：teacher 和 student 的 `g_s` 是**共享**的（warm-start 时是同一份权重）。
如果只加 `L_pix` 不加主 loss 的 distortion 项，student 会把 `g_s` 拉向 teacher，
但 teacher 的 `g_s` 是配 teacher 的 latent 训练的 → 会互相拉扯。
**建议：主 loss 的 distortion 项权重保持 1.0，`L_pix` 只作为小的辅助项。**

### 2.3 蒸馏项 B：逐元素尺度/均值回归（teacher per-step scales/means）

这是**最贴合 HPCM 结构**的蒸馏目标，因为：

- teacher 每次 context 调用都产出 `(scales, means)`；
- student 少了几次调用，**冻结的那些 group 的 (scales, means) 就是 teacher 那一步的
  近似替代** → 直接回归它们能直接把 teacher 的「码率知识」搬过来。

具体做法（对 schedule A-4，s1/s2/s3 各有对应）：

| student 的哪一次调用 | 对齐 teacher 的哪一次 | 说明 |
|---|---|---|
| s1 iter 1 | teacher s1 iter 1 | 同一 stage 同一位置，**直接对齐** |
| s2 iter 0 | teacher s2 iter 0 | 同上 |
| s2 iter 1,2（冻结） | teacher s2 iter 1,2 | 冻结值应逼近 teacher 的对应值 |
| s3 iter 0,1 | teacher s3 iter 0,1 | 同上 |
| s3 iter 2..5（冻结） | teacher s3 iter 2..5 | 同上 |

损失：

```
L_scale = mean( (log scales_S - log scales_T)² )      # 在 log 域做，避免尺度差异被放大
L_mean  = mean( (means_S - means_T)² )
L_param = L_scale + α · L_mean      (α ≈ 0.1 ~ 1.0)
```

**为什么在 log 域做 scale 的回归**：`scales` 被 `LowerBound(0.12)` 夹住
（`entropy_models.py:49`），量级差异很大；直接做 MSE 会被大 scale 主导。
log 域等价于让**码率**（`log likelihood`）对齐，这才是我们真正在乎的量。

**重要**：teacher 的 scales/means 是用 **teacher 自己量化后的 latent** 算出来的，
student 用的是 **student 自己量化后的 latent**。两者不完全一样，
所以这是一个「软目标」而不是「硬标签」，权重不能太大。

### 2.4 蒸馏项 C：码率对齐（rate matching，最重要）

```
L_rate = | R_S - R_T |          R = bpp of the y stream (+ z stream)
```

理由：我们要的目标是「**相同或更好的 R-D**」，而减步后最直接的损失就是**码率上升**
（【实测】未训练时 A-4 +57.4%、B-3 +64.2%，见 `STEP_BUDGET.md` §7.3）。
`L_rate` 直接把码率拉回 teacher 的水平。

实现上有两种：
- **逐 group 的 rate 对齐**（更好）：对 11 个 group 分别算
  `-log2 P_S(group)` 和 `-log2 P_T(group)`，做差。这要求 teacher 的每组概率
  都能算出来（需要 teacher 的 scales + student 的符号）。
- **整体 bpp 对齐**（简单，先做这个）。

### 2.5 总损失

```
L = λ·255²·MSE(x_hat_S, x) + R(y_S) + R(z_S)          # 主（真实熵模型）
  + w_pix · ||x_hat_S - x_hat_T||²                      # 蒸馏 A
  + w_par  · L_param                                   # 蒸馏 B
  + w_rate · |R_S - R_T|                                # 蒸馏 C
```

建议初值：`w_pix = 0.2`, `w_par = 0.1`, `w_rate = 0.5`（相对主 loss 的量级）。

---

## 3. 三阶段训练计划

### 阶段 0（准备，不计入训练）

| 动作 | 说明 |
|---|---|
| 0.1 | 用 `build_student_from_teacher`（`prep/reduced_ctx.py`）做 checkpoint surgery |
| 0.2 | **验证等价性**：用完整 schedule `(1,3,6)` 构造 student，断言与 teacher 重建 `max|Δ| == 0.0`（【实测】已通过，见 `mask_algebra_results.json`） |
| 0.3 | 验证每个 schedule 的 round-trip `max|Δ| == 0.0`（【实测】已通过） |
| 0.4 | 冻结 `g_a`（可选）：把 teacher 的 `g_a` 固定，只训 context + `g_s` + hyper |
| 0.5 | 准备评测集：Kodak (24 张)、CLIC Pro Valid (41 张)、Tecnick (100 张) —— 见 `data_audit.md` |

### 阶段 1：student-only 微调（先让 student 适应新 schedule）

**目的**：先在**没有 teacher 监督**的情况下，让 student 适应「少几次 context 调用」
这个新的结构（尤其是冻结的那几个 group 需要重新学一套概率模型）。

| 项 | 值 | 依据 |
|---|---|---|
| 损失 | **只有主损失**（真实 GGM 熵模型 + MSE） | 阶段 1 不需要 teacher |
| 可训练参数 | 全部 student 参数（`g_a` 若冻结则除外） | |
| λ | 0.013 | 对齐 `README.md:89` 的 λ=0.013 MSE 模型 |
| 优化器 | Adam, β1=0.9, β2=0.999 | 论文 §4.1 |
| LR | **1e-4 → 3e-5 → 1e-5 → 1e-6**（沿用仓库 `train.py:318-323` 的四档形状，按比例缩短） | 仓库既有 |
| batch | 32（若 4070 显存不够降到 16 或 8，用梯度累积补到 32） | 论文 §4.1 / `train.py:223` |
| patch | 256×256 | 论文 §4.1 / `train.py:238-242`；**256 是硬下限**（【实测】`min_resolution_results.json`） |
| 图像量 | 1 M image-views（≈ 32 k 张 256×256 crop 各看 31 次） | §6 |
| 预计 GPU 时间 | 【推算】A-4 约 **0.8 h**（bs=8, 15 TFLOP/s 假设）；从零训练则约 **8.5 h**（10 M views） | `train_cost_results.json` |

**关键检查点**：阶段 1 结束时，学生的 bpp 应该从「未训练的 +57%」明显回落。
如果没回落，说明冻结的 group 概率模型完全没在学 → 检查梯度是否真的流到了
被冻结 group 所用的 adaptor / attention（见 §6.3 的陷阱）。

### 阶段 2：蒸馏（teacher 重建 + teacher scales/means）

**目的**：把 teacher 的「码率知识」显式灌进 student，弥补减步带来的码率损失。

| 项 | 值 |
|---|---|
| 损失 | 主损失 + 蒸馏 A + 蒸馏 B + 蒸馏 C（§2.5） |
| teacher | `hpcm-large-0.013.pth`，`eval()` + `torch.no_grad()`，**不更新** |
| teacher 输入 | 与 student **完全相同的** `x`（或同一份缓存的 `y`/`params`） |
| 可训练参数 | 同阶段 1 |
| LR | **3e-5 → 1e-5 → 1e-6**（比阶段 1 低一档，因为是精调） |
| batch | 同阶段 1 |
| 图像量 | 500 k image-views |
| 预计 GPU 时间 | 【推算】A-4 约 **0.4 h**（bs=8, 15 TFLOP/s），含 teacher forward |

**教师前向是否要梯度**：**不要**。teacher 只做 `no_grad` 前向。

**要不要给 teacher 也做监督**：**不要**。teacher 已经是 SOTA，
让它跟着 student 的 loss 一起动会破坏 teacher 的参考价值
（典型 collapse）。teacher 永远是 `eval()` + `no_grad()`。

### 阶段 3：联合 R-D + 真实熵模型（收尾，出最终模型）

**目的**：去掉蒸馏项，只留真实 R-D，让 student 落在**自己的** R-D 曲线上
（而不是一直往 teacher 上贴）。这一步是必须的：
- 蒸馏项会把 student 拉向 teacher 的分布；
- 但 student 的结构不同（context 更少），最优 R-D 点也不同；
- 最后一步由真实熵模型决定「在 student 自己的结构下，码率和失真的最优平衡点在哪」。

| 项 | 值 |
|---|---|
| 损失 | **只有主损失**（真实 GGM 熵模型） |
| LR | **1e-5 → 1e-6**（低 LR 精修） |
| batch | 同上 |
| 图像量 | 500 k image-views |
| 预计 GPU 时间 | 【推算】A-4 约 **0.4 h** |

**评测**：每 5000 step 在 Kodak 上评一次，画 R-D 点，和 teacher 的 λ=0.013 点对比。
目标：**同一 bpp 下 PSNR 不低于 teacher**（用户目标：same or better R-D）。

### 阶段时长汇总（图像量视角）

| 阶段 | image-views | 依据 |
|---|---|---|
| 1 | 1 M | 论文用 2 M steps × bs 32 = 64 M image-views 从零训练；微调只需 1/64 |
| 2 | 500 k | 蒸馏是「引导」而非「学习全部结构」，数据量需求低一个量级 |
| 3 | 500 k | 收尾精修 |
| **合计** | **2 M** | |

【推算】在 4070 Laptop（bs=8, 15 TFLOP/s 假设）上，A-4 合计约 **1.6 GPU-hours**；
从零训练同一架构需要约 **8.5 GPU-hours / 10 M views**（§6）。

---

## 4. warm-start：从 teacher checkpoint 到 student

### 4.1 key 重映射（完整表见 `STEP_BUDGET.md` §5.2）

```python
from reduced_ctx import build_student_from_teacher
student, new_sd, dropped = build_student_from_teacher(
    teacher_sd, ctx_s1=1, ctx_s2=1, ctx_s3=2)     # schedule A-4
```

规则：
1. `g_a` / `g_s` / `h_a` / `h_s` / `attn_s1..s3` / `context_net` / `y_spatial_prior_*`
   → **原样拷贝**；
2. 三个 adaptor 列表 → **只保留前 `ctx_sN` 项，下标不变**；
3. `adaptive_params_list.{0..9}` → **teacher checkpoint 里没有**（实测），
   **新建为全 1**（= teacher 实际使用的值，见 `STEP_BUDGET.md` §5.0）。

### 4.2 验证（必做，1 分钟）

```python
# 用完整 schedule 构造 student → 必须与 teacher 逐 bit 相同
full, _, _ = build_student_from_teacher(teacher_sd, 1, 3, 6)
full.eval()
assert (full(x)['x_hat'] - teacher(x)['x_hat']).abs().max().item() == 0.0
```

【实测】已通过：`max |x_hat_teacher - x_hat_student| = 0.0`（`mask_algebra_results.json`）。
**这条断言如果失败，说明 key 映射错了，后面全部白搭。**

### 4.3 初始化的选择

| 初始化 | 说明 | 评价 |
|---|---|---|
| **拷贝 teacher（推荐）** | 如上 | ✅ 实测逐 bit 等价，且天然是一个不错的起点 |
| 冻结 group 重新初始化 | 把被冻结 group 用的 adaptor 随机初始化 | ❌ 会破坏等价性，且浪费了 teacher 的知识 |
| 全随机 | — | ❌ 阶段 1 要 100× 更多的数据 |

**核心洞察**：减步后的 student **在结构上是 teacher 的严格子图**——
它用的每一个模块（`g_a`、`g_s`、保留下来的 adaptor、`attn_*`、`context_net`）
都是 teacher 里训练好的那个，**只是调用次数变少了**。
所以拷贝初始化已经是一个「合理但不自洽」的模型：
它知道每个模块该做什么，但不知道「在没有后续 context 的情况下该怎么建模」。
阶段 1 的工作就是把这个「不自洽」修好。

---

## 5. 成本：蒸馏比微调贵多少

【实测】FLOPs（`prep/train_cost_results.json`，256×256，batch 1）：

| 模型 | forward | backward | fwd+bwd |
|---|---|---|---|
| teacher-10 | 165.32 GF | 520.70 GF | 686.02 GF |
| A-4 | 101.06 GF | 264.91 GF | 365.98 GF |
| B-3 | 86.15 GF | 205.40 GF | 291.55 GF |
| C-4 | 88.46 GF | 214.26 GF | 302.72 GF |
| D-2 | 71.24 GF | 146.78 GF | 218.03 GF |

蒸馏一步的 FLOPs = student fwd+bwd + teacher forward：

| schedule | student | +teacher fwd | 相对纯微调的额外开销 |
|---|---|---|---|
| A-4 | 365.98 | +165.32 = 531.30 GF | **+45%** |
| B-3 | 291.55 | +165.32 = 456.87 GF | **+57%** |
| C-4 | 302.72 | +165.32 = 468.04 GF | **+55%** |

> 注意：teacher forward 是 `no_grad`，但 FLOP 数不变（只是不算反向）。
> **如果用 latent cache 预存 teacher 的 scales/means，额外开销 → 0**，
> 代价是存储（见 §1.1）。

【推算】以 4070 Laptop、bs=8、15 TFLOP/s 有效吞吐、500 k image-views 为例：

| 场景 | GPU-hours |
|---|---|
| 阶段 1（纯微调，1 M views, A-4, bs=8） | **0.8 h** |
| 阶段 2（蒸馏，500 k views, A-4, bs=8） | **0.4 h** |
| 阶段 3（收尾，500 k views, A-4, bs=8） | **0.4 h** |
| **合计** | **≈ 1.6 h** |
| 从零训练（10 M views, A-4, bs=8） | **8.5 h** |
| 从零训练（10 M views, teacher-10, bs=8） | **15.9 h** |

完整敏感性表见 `prep/train_cost_results.json` 的 `extrapolated.gpu_hours`
（含 8 / 15 / 25 TFLOP/s 三档 × bs 4/8/16 × 4 个场景）。

---

## 6. 数据：teacher 和 student 各看到什么

### 6.1 同一批图，但「看到」的方式不同

| | teacher | student |
|---|---|---|
| 输入 | `x`（256×256 crop） | **同一个** `x` |
| `g_a` | 共享（warm-start 后同一份权重，阶段 1 可冻结） | 同 |
| `y` | `g_a(x)` | 同（逐 bit 相同） |
| `z` / `params` | `h_a(y)` / `h_s(z_hat)` | 同（若 `h_a`/`h_s` 也冻结） |
| context 调用 | 10 次 | 3~4 次 |
| 梯度 | 无（`no_grad`） | 有 |

**所以「teacher 需要同样的 latent」这个要求是自动满足的**——
只要两边共用 `g_a`/`h_a`/`h_s`，latent 就逐 bit 相同。
如果阶段 1 让 `g_a` 一起训了，那 teacher 的 latent 就会与 student 漂移 →
**必须把 teacher 的 `g_a` 冻结**（或每步用 student 的 `g_a` 算 teacher 的输入，
但那样 teacher 的前向就要开梯度，代价大 3 倍）。

> **决策建议：阶段 1 就冻结 `g_a` 和 `h_a`/`h_s`。**
> 理由：(a) 保证 teacher/student 的 latent 严格一致；
> (b) `g_a`/`h_s` 已经是收敛的，重新训它们会破坏 teacher 的参考；
> (c) 省掉 `g_a`/`h_s` 的梯度 = 省约 40% 的 backward FLOP
> （g_a 11.8 M + g_s 11.8 M + h_a 3.2 M + h_s 6.1 M 参数，
> 但 FLOP 上 g_a 是大头）。

### 6.2 三阶段的数据需求（分「最低」和「推荐」）

| 阶段 | 最低（能跑通、看到码率下降） | 推荐（能拿到可用的 R-D 点） |
|---|---|---|
| 1 微调 | 200 k image-views | **1 M** |
| 2 蒸馏 | 100 k image-views | **500 k** |
| 3 收尾 | 100 k image-views | **500 k** |
| **合计** | **400 k** | **2 M** |

依据：
- 论文从零训练用了 **2 M steps × bs 32 = 64 M image-views**（§0 的论文引文）；
- 我们是**从收敛的 teacher 出发**，只需适应新结构，
  经验上 1/32 ~ 1/64 的数据量足够（1~2 M views）；
- 阶段 2/3 是引导 + 精修，数据需求再低一个量级。

### 6.3 三个必须避开的陷阱

1. **同一个 model 实例先 inference 再 training 会炸**。
   `base.py:155-165` / `194-206` / `257-279` 把 mask 张量**缓存在 model 实例上**。
   如果先跑 `torch.inference_mode()`，缓存里留下的是 inference tensor，
   之后 `loss.backward()` 会报
   `RuntimeError: Inference tensors cannot be saved for backward`。
   → **每个阶段用新的 model 实例**。（本项目实测踩到并已修复，见 `entropy_share.py` 注释。）

2. **`adaptive_params_list` 在 upstream 的 HPCM-Large 里根本不受训**。
   它是普通 list 不是 `nn.ParameterList`（实测：checkpoint 里 0 个相关 key）。
   如果不修，student 的这 10 个参数永远停在 1.0，
   而 `y_spatial_prior` 的输出要乘它（`HPCM_Large.py:125, 145`）→
   **等效于冻结了一个可学习的缩放因子**，会白白损失一点 R-D。
   → 修复方式见 `STEP_BUDGET.md` §5.0。

3. **别把 teacher 的 loss 加进总 loss**。只加**蒸馏项**（teacher 的输出作为目标），
   不要加 teacher 的 R-D loss 本身。

---

## 7. 剪枝路径（用户要求「可剪枝」）

减步方案本身**不是**剪枝（保留全部权重，只少用几个 adaptor）。
真正的剪枝对象和顺序（参数量实测见 `STEP_BUDGET.md` §5.1）：

| 顺序 | 目标 | 参数量 | 占比 | 剪法 | 预期效果 |
|---|---|---|---|---|---|
| 1 | `y_spatial_prior_s3.branch_1` 的 4 个 DWConvRB | ~13.3 M | 14.8% | 减到 2 层 | s3 context 调用变快，但**这是解码瓶颈**，慎 |
| 2 | `y_spatial_prior_s1_s2` 的 `mlp_ratio` 4→2 | ~7.7 M | 8.6% | 改 `res_blk.py:21` 默认 | 深度可分离，几乎无损 |
| 3 | `attn_s1/s2/s3` 的 `num_heads` 32→16 | ~2.5 M | 2.8% | 改 `HPCM_Large.py:148` | 注意力是 s3 的算力大头 |
| 4 | `g_s` 减层 | 可变 | — | — | **4K 解码的真正瓶颈（21.05 s）** |

> **顺序上的重要判断**：如果最终目标是「4K 解码更快」，
> **先剪 `g_s`（21.05 s）比剪 context（34.91 s）更划算**——
> 减 context 步数已经把 context 打到 8~13 s，此时 `g_s` 变成了新的第一瓶颈。
> 具体数字见 `STEP_BUDGET.md` §4.3。

**剪枝 + 蒸馏的顺序**：先做**减步**（本文档）→ 再做**蒸馏**（本文档）→
最后才做**结构剪枝**（每剪一次都要重新跑一轮阶段 2+3）。
因为剪枝会改变模型结构，先蒸馏再剪会白做。

---

## 8. 验收标准（怎么算「做成了」）

| # | 标准 | 怎么测 |
|---|---|---|
| 1 | checkpoint surgery 正确 | 用完整 schedule 构造的 student 与 teacher 重建 `max|Δ| == 0.0`（【实测】已通过） |
| 2 | 码流可解 | 每个 schedule 的 round-trip `max|Δ| == 0.0`（【实测】已通过） |
| 3 | 解码加速达标 | 4K 解码时间对比 teacher（【推算】A-4 = 37.16 s vs teacher 59.27 s，1.59×） |
| 4 | **R-D 不退化** | Kodak 上同 bpp 的 PSNR ≥ teacher（λ=0.013），**这是用户的目标，必须实测** |
| 5 | 多个 λ 可用 | 至少训 λ=0.013 和 λ=0.025 两个点画 R-D 曲线 |
| 6 | 显存可接受 | 训练峰值 < 4070 Laptop 的 8 GB（见 `data_audit.md` §6） |

**#4 是唯一真正重要的验收标准，且本次交付物无法验证它**
（本次不训练任何模型）。§7 的未训练码率 +57% 说明**必须训练**，
本文档的方案是「怎么训练」。

---

## 9. 附录：可直接用的代码骨架

```python
# distill_train.py 骨架（本次未实现，只给结构）
import torch, math, torch.nn.functional as F
from reduced_ctx import build_student_from_teacher, SCHEDULES

teacher = HPCM(); teacher.load_state_dict(teacher_sd, strict=True); teacher.eval()
for p in teacher.parameters(): p.requires_grad_(False)

student, _, _ = build_student_from_teacher(teacher_sd, *SCHEDULES['A-4'])
student.train()

# 冻结 g_a / h_a / h_s：保证 teacher 和 student 的 latent 逐 bit 一致
for m in (student.g_a, student.h_a, student.h_s):
    for p in m.parameters(): p.requires_grad_(False)

opt = torch.optim.Adam(filter(lambda p: p.requires_grad, student.parameters()),
                        lr=1e-4, betas=(0.9, 0.999))

def rd_loss(out, target, lmbda=0.013):
    n = target.shape[0] * target.shape[2] * target.shape[3]
    bpp = sum((torch.log(l).sum() / (-math.log(2) * n))
              for l in out['likelihoods'].values())
    mse = F.mse_loss(out['x_hat'], target)
    return lmbda * 255**2 * mse + bpp, bpp, mse

for x in loader:
    opt.zero_grad()
    out_s = student(x)
    loss, bpp, mse = rd_loss(out_s, x)

    with torch.no_grad():
        out_t = teacher(x)
        # 蒸馏 A：像素对齐
        loss = loss + 0.2 * F.mse_loss(out_s['x_hat'], out_t['x_hat'])
        # 蒸馏 B/C：需要在 forward_hpcm 里额外返回每步的 (scales, means)
        #            -> 见 STEP_BUDGET.md 的改造建议

    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    opt.step()
```

> **实现提示**：`forward_hpcm` 目前只返回 `(y_res, y_q, y_hat, scales_hat)`，
> 拿不到每一步的 (scales, means)。要做蒸馏 B/C，需要**加一个可选的
> `collect_context` 标志**，把每步的 (scales, means) 收集进一个 list 返回。
> 编码路径（`write=True`）不受影响。

---

## 10. 附：本文引用的实测文件

| 文件 | 内容 |
|---|---|
| `prep/_probe.py` → `ckpt_key_inventory.json` | checkpoint key、参数统计（证实 `adaptive_params_list` 缺席） |
| `prep/reduced_ctx.py` | student 实现 + surgery + 完整 schedule 等价性验证 |
| `prep/mask_algebra.py` → `mask_algebra_results.json` | 逐 bit 等价、round-trip、未训练码率 |
| `prep/train_cost.py` → `train_cost_results.json` | FLOPs、训练步耗时、4070 GPU-hours 投影 |
| `prep/min_resolution.py` → `min_resolution_results.json` | 256×256 硬下限 |
| `prep/mem_probe.py` → `mem_probe_results.json` | 激活显存与缩放律 |
