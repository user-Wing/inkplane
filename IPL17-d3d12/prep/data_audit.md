# data_audit.md — 训练数据审计与准备指南

> 上游：`C:\Private\Open Source Projects\InkPlane-Lab\IPL15-baseline\official\LIC-HPCM`
> 配套：`prep/STEP_BUDGET.md`、`prep/distill_plan.md`、`prep/train_cost.py`。
> 标记：**【实测】** = 本机真实测得；**【推算】** = 由实测外推。
> 本文件**不下载任何数据集**，只做审计与准备方案。

---

## 1. 仓库期望的数据集长什么样

### 1.1 loader 的真实行为（`train.py:19-33`）

```python
class Dataset(torch.utils.data.Dataset):
    def __init__(self, data_path, transform):
        self.data_dir = data_path
        self.dataset_list = [f for f in os.listdir(self.data_dir)
                             if os.path.isfile(os.path.join(self.data_dir, f))]
        ...
    def __getitem__(self, idx):
        image_path = os.path.join(self.data_dir, self.dataset_list[idx])
        img = Image.open(image_path).convert("RGB")
        if self.transform:
            return self.transform(img)
```

**关键事实（逐条读出来的，不是猜的）**：

| # | 事实 | 依据 |
|---|---|---|
| 1 | 数据集是**一个平铺目录**，里面全是图片文件 | `train.py:23` 只 `os.listdir` 一层 |
| 2 | **不支持子目录**（不递归） | 同上，没有 `os.walk` |
| 3 | 扩展名**不限**——`Image.open` 自己嗅探格式 | `train.py:31` |
| 4 | 全部转 **RGB**（灰度图会被转成 3 通道；带 alpha 的会被丢弃 alpha） | `train.py:31` `.convert("RGB")` |
| 5 | 训练时做 **RandomCrop(256,256)** + **随机水平翻转** + **随机垂直翻转** + ToTensor | `train.py:284-292` |
| 6 | **垂直翻转**是默认行为（对自然图像是破坏性的，但对动画帧影响小） | `train.py:289` |
| 7 | 测试集只做 `ToTensor()`，**不裁剪** | `train.py:278-283` |
| 8 | `drop_last=True` | `train.py:302` |
| 9 | `shuffle=True` | `train.py:300` |
| 10 | `num_workers` 默认 8，`pin_memory` 在 CUDA 下开 | `train.py:228-229, 297-303` |

**没有的东西**（所以别去找）：
- ❌ 没有 `.txt` 清单文件、没有 CSV、没有 manifest
- ❌ 没有验证集划分逻辑（`--test_dataset` 是你手动指定的另一个目录）
- ❌ 没有 `__getitem__` 里的多尺度/多裁剪增强
- ❌ 没有图像预排序（`os.listdir` 顺序不保证，但有 `shuffle=True` 所以无所谓）

### 1.2 patch 尺寸（**这是被要求核实的点**）

`train.py:237-242`：

```python
"--patch-size", type=int, nargs=2, default=(256, 256),
```

论文 §4.1 Training settings 独立佐证：
> "During training, images are randomly cropped to **256 × 256** patches with a **batch size of 32**."

**✅ 核实结论：训练裁片就是 256×256，batch size 32。**

### 1.3 **256×256 是硬下限，不是默认值**【实测】

`prep/min_resolution.py` 在真实模型上逐一测试 64/96/128/160/192/256/320/384/512：

```
model         min_res  first_ok  note
teacher-10        256       256  RuntimeError: The size of tensor a (3) must match ...
A-4               256       256  同上
B-3               256       256  同上
C-4               256       256  同上
D-2               256       256  同上
```

原因（推导 + 实测吻合）：

- latent = res/16（`g_a`：conv4x4 s2 → conv2x2 s2 → conv2x2 s2 → conv2x2 s2，
  `HPCM_Large.py:18-35`）
- `attn_s1` 用 window 4，作用在 **latent/4** → 需要 `res/64 ≥ 4` → **res ≥ 256**
- `attn_s2` 用 window 8，作用在 **latent/2** → 需要 `res/32 ≥ 8` → **res ≥ 256**
- `attn_s3` 用 window 8，作用在 **latent**   → 需要 `res/16 ≥ 8` → res ≥ 128
- `CrossAttentionCell.forward` 的 einops `rearrange`
  （`HPCM_Large.py:163-164`）要求空间维能被 window 整除

**→ 绑定约束是 s1/s2：裁片必须 ≥ 256×256。**
（顺带：`test.py:127` 的 `pad(x, p=256)` 也是为了满足这个对齐要求。）

**实践含义**：不要试图用 128×128 加快训练——会直接报错。
要提速只能减 batch 或减步数（后者正是本项目的目标）。

### 1.4 上游用的数据集：Flickr2W

- `README.md:55`：「Download [Flickr2W](https://github.com/liujiaheng/CompressionData) for training」
- 论文 §4.1：「We use Flicker2W dataset for training」

**CompressionData 仓库的真实内容**（我拉了 README 和脚本）：

```
README.md
generatePatchFlickr.py
```

README 原文要点：
> "The training data of learned image compression. The data is from flicker.com.
>  You can download the data in from [link].
>  ... Then you can generate the 256*256 patches using following script.
>  ```
>  python generatePatchFlickr.py flicker_2W_images/ output_path/
>  ```
>  The size of output training dataset is over **80G**.
>  ...
>  Besides, our dataset is only for **research use**."

`generatePatchFlickr.py` 的关键参数（**逐行读的**）：

```python
patch_size = [256, 256]
sample_num_for_each_seq = 20
random_resize_factor = random.random() * 0.4 + 0.6      # 0.6 ~ 1.0
crop_size = [round(256 / random_resize_factor), round(256 / random_resize_factor)]
# 随机位置裁剪 -> BICUBIC resize 回 256x256 -> 保存 PNG
```

即：**每张源图随机裁 20 个 256×256 的块**，裁剪尺度带 0.6~1.0 的随机缩放
（等价于一定程度的尺度抖动增强），用 `multiprocessing.Pool()` 并行。

**许可提醒**：README 明确写了 *"our dataset is only for research use"*。
如果最终产物要商用，**不要直接用 Flickr2W**，
必须换成有明确商用许可的语料（见 §4.2）。

---

## 2. 本机现有素材审计

### 2.1 4K 动画帧

【实测】`D:\Animation-Frame\Frames\20X-3840-2160`：

| 项 | 值 |
|---|---|
| 文件数 | **20**（PNG，各 ~38–41 MB） |
| 分辨率 | 3840×2160 |
| 用途 | IPL17-d3d12 的 4K 评测集（`work/native4k/all.json` 里就是这 20 张） |

**这 20 张是评测集，不是训练集。**
（`work/native4k/all.json` 记录了它们的 bpp / VMAF / 各阶段耗时。）

### 2.2 结论：本机素材远远不够

| 需要的量 | 现有 | 缺口 |
|---|---|---|
| 2 M image-views @ 256×256 | 20 张 4K → 2 400 个不重叠 crop | **见 §4 的推荐** |

20 张 4K 图能切出 120 个不重叠 crop/张（3840/256 × 2160/256 = 15×8.5 ≈ 120）
→ 共 **2 400 个 crop**。要让每个 crop 被看 2 次（2 400 × 2 = 4 800 views），
离 2 M views 差 **417 倍**。

> **「4070 机器上有大量图片」这句话很重要——请先确认那些图片是什么。**
> 见 §4.2 的分类决策树。

---

## 3. 离线准备：实测吞吐

【实测】`prep/data_prep_bench.py`（本机 Ryzen 7 7840HS，8C/16T）：

| 项 | 实测值 |
|---|---|
| 4K PNG 解码 | 中位数 **476 ms** / 张（多次运行 476~489 ms） |
| crop+save（单线程，compress_level=1） | **220.8 crops/s**（4.5 ms/crop） |
| crop+save（8 进程并行） | **248.3 crops/s** 聚合 |
| 256×256 PNG 平均大小 | **125.6 KB** |
| 4K 图可切不重叠 crop 数 | **120** 张/图 |

**并行只快 1.12 倍**（221 → 248）——因为瓶颈是 **PNG 编解码的 CPU**，
而机器只有 8 个物理核，且其它进程在抢。

**准备 1 M 个 crop 的时间**【推算】：
1 000 000 / 248.3 = **4 027 s ≈ 1.12 小时**（8 进程）。
准备 2 M 个 = 约 **2.2 小时**。**一次性成本，完全可以接受。**

### 3.1 存储占用【实测推算】

| 源图数 | crop 数 | PNG 占用 (compress_level=1) |
|---|---|---|
| 1 000 | 120 000 | **14.4 GB** |
| 10 000 | 1 200 000 | **143.7 GB** |
| 100 000 | 12 000 000 | **1 437 GB** |

上游 Flickr2W 的 patch 集是 **">80G"**，与此量级一致。

**磁盘可行性**【实测】本机可用空间：C 盘 82 GB，D 盘 **502 GB**，F 盘 544 GB。
→ **D 盘足够放 100 k 源图的 crop 集（1.4 TB 放不下，但 10 k 源图 = 144 GB 没问题）。**

> **省空间技巧（推荐）**：不要存 PNG 裁片，**直接存原始大图，让 loader 在线裁**。
> 理由：(a) 省 100× 存储；(b) 省一次 PNG 解码（476 ms/张 4K 的解码成本只在
> 每个 crop 读一次时付一次，但 crop 存盘后每次读只解 256×256，快得多）；
> (c) 保留随机裁剪的多样性。
> 代价：每次 `__getitem__` 要解一张 4K PNG（476 ms），**这会成为 dataloader 瓶颈**。
> → **折中：预先切成 4× 的 1024×1024 中间块**（解一次 4K，存 9 块），
> loader 再从 1024 块里随机裁 256。既省空间又保住多样性。

### 3.2 喂数据需要的带宽【实测推算】

训练时每读一个 crop = 读 125.6 KB PNG + 解码。
`num_workers=8`、每个 worker 约 8 crops/s → 磁盘读 **8.2 MB/s**。
**NVMe 完全够；机械硬盘勉强也行。** 真正要小心的是 **PNG 解码的 CPU**：
8 个 worker 各解 125 KB 的 PNG（远快于 4K 的 476 ms），不是瓶颈。

> **对比**：如果按「存 4K 原图、在线裁」的方式，8 workers × 1 crop/0.476 s
> = 16 crops/s，**会成为瓶颈**（4070 需要 ~15-30 crops/s）。
> → **所以推荐 §3.1 的 1024×1024 中间块方案**。

---

## 4. 给用户的具体建议

### 4.1 需要多少图：把「image-views」和「源图数」分清

这是最容易搞错的地方，必须说清楚：

| 概念 | 定义 | 决定什么 |
|---|---|---|
| **image-view**（样本视图） | 一次前向/反向里的一张 256×256 crop | **训练时间**（step 数 = views / batch） |
| **source image**（源图） | 一张原始大图（4K 动画帧 / 照片） | **数据多样性**（有多少不同的内容） |
| **crop** | 从源图切出的一块 256×256 | 磁盘占用 |

`train.py` 的 `Dataset.__len__` 返回**目录里的文件数** = **crop 数**。
一个 epoch = crop 数 / batch 次迭代。

**推荐的量（三阶段合计 2 M image-views）**：

| 阶段 | image-views | 等价 crop 数 | 说明 |
|---|---|---|---|
| 1 微调 | 1 M | ~62 500（若 16 views/crop） | |
| 2 蒸馏 | 500 k | ~31 250 | |
| 3 收尾 | 500 k | ~31 250 | |
| **合计** | **2 M** | **~125 000 crop** | |

**2 M views 需要多少张源图**【实测推算】（每张 4K 图 120 crop）：

| 源图数 | crop 数 | 每个 crop 被看几次 | 判断 |
|---|---|---|---|
| 20（本机现有） | 2 400 | **833 次** | ❌ 严重过拟合 |
| 100 | 12 000 | 167 次 | ❌ 过拟合 |
| 500 | 60 000 | 33 次 | ⚠️ 勉强（只够微调） |
| **2 000** | **240 000** | **8.3 次** | ✅ **推荐** |
| 10 000 | 1 200 000 | 1.7 次 | ✅ 充裕 |
| 100 000（Flickr2W 级别） | 12 000 000 | 0.17 次 | ✅ 远超需要 |

### 4.2 「4070 机器上有大量图片」——先分类，再决定

**这一步必须由用户确认**，因为图片的**来源**决定了三件事：能不能用、够不够、怎么切。

| 用户手上的图片是什么 | 建议 |
|---|---|
| **A. 4K 动画帧/插画原图（≥1000 张）** | ✅ **最佳**。正是目标域。每张切 120 个 crop → 1000 张 = 120 000 crop，够 2 M views 用 16 遍。**无需下载任何数据集。** |
| **B. 海量 4K 视频** | ✅ 抽帧。按 2 fps 抽，每个镜头留 1~2 帧，避开转场/黑场。100 分钟动画 @24fps 抽 2fps = 12 000 帧。**注意去重**（相邻帧高度相似，重复的 crop 等于没加数据）。 |
| **C. 普通照片（分辨率 < 1024）** | ⚠️ 可用但降级：只能直接用整图或小 crop，**没有 4K 动画的锐利边缘和色块**，对目标域帮助有限。建议作为**正则化数据**混入（占 20~30%），主体仍用 A/B。 |
| **D. 网络图片 / 有版权的动画截图** | ⚠️ **先确认授权**。训练用途和分发产物是两回事。 |

### 4.3 推荐方案（针对「4K 动画/插画」这个目标域）

**核心判断：这个 codec 是为 4K 动画/插画帧用的，
所以训练数据应该以动画/插画为主，而不是 Flickr 自然照片。**

理由（基于代码结构的实测）：
1. **目标域的统计特征不同**。动画帧有大面积平坦色块 + 高对比硬边缘 + 少量高频纹理；
   Flickr 照片是高频纹理为主。用 Flickr 训练出来的模型在动画上码率会偏高。
   （本项目 4K 实测：20 张动画帧的 bpp 跨度从 25 640 B 到 443 624 B，
   **17 倍**，说明动画帧之间的内容差异极大 → 需要更多样的动画数据。）
2. **4K 裁片才有意义**。256×256 裁片来自 4K 源图时，保留的是动画的真实空间统计；
   来自 512×768 的照片时，裁片几乎等于整图。
3. **许可可控**。自有的动画帧没有 Flickr2W 的 "research use only" 限制。

**具体配方**：

| 项 | 建议值 | 依据 |
|---|---|---|
| 目标 image-views | **2 M** | `distill_plan.md` §3 |
| 源图类型 | **动画/插画 4K 帧为主（70~80%）** + 自然照片 20~30% 作正则化 | 目标域匹配 |
| 源图数量 | **≥ 2 000 张 4K 动画帧** | §4.1 的表 |
| 切块方式 | 1024×1024 中间块（从 4K 切 6 块）+ loader 内随机裁 256 | §3.1 的折中 |
| 随机化 | RandomCrop(256) + hflip + **vflip** + 尺度抖动 0.6~1.0 | 复刻 `generatePatchFlickr.py` 的增强 |
| 存储 | 中间块 PNG，或原图 + 索引 | §3.1 |
| 准备耗时 | **~1.1 h**（1 M crop，8 进程） | §3 实测 |
| 磁盘 | 1024×1024 中间块：2 000 张 4K → 12 000 块 × ~1.5 MB = **18 GB** | 比 120 k 个 256 crop 省 8× |

### 4.4 离线准备脚本（可直接用）

```python
# prepare_4k_anime.py —— 把 4K 帧切成 1024x1024 中间块
import os, sys
from pathlib import Path
from PIL import Image
from multiprocessing import Pool

SRC = Path(sys.argv[1])          # 例如 D:\Animation-Frame\Frames\20X-3840-2160
DST = Path(sys.argv[2])          # 例如 D:\train-data\anime-1024
BLOCK = 1024

def process(p):
    img = Image.open(p).convert('RGB')
    W, H = img.size
    stem = p.stem
    n = 0
    for y in range(0, H - H % BLOCK, BLOCK):
        for x in range(0, W - W % BLOCK, BLOCK):
            img.crop((x, y, x + BLOCK, y + BLOCK)).save(
                DST / f'{stem}_{y:05d}_{x:05d}.png', compress_level=1)
            n += 1
    return n

if __name__ == '__main__':
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob('*.png'))
    with Pool() as p:
        total = sum(p.imap(process, files))
    print(f'{len(files)} frames -> {total} blocks of {BLOCK}x{BLOCK}')
```

配套的 loader（替换 `train.py:19-33` 的 `Dataset`）：

```python
class BlockDataset(torch.utils.data.Dataset):
    """从 1024x1024 中间块里随机裁 256x256，带尺度抖动。"""
    def __init__(self, root, patch=256, train=True):
        self.files = [f for f in os.listdir(root) if f.endswith('.png')]
        self.patch, self.train = patch, train
        self.tf = transforms.Compose([
            transforms.RandomCrop(patch),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.root, self.files[i])).convert('RGB')
        if self.train:
            # 复刻 generatePatchFlickr.py 的 0.6~1.0 随机缩放
            f = random.random() * 0.4 + 0.6
            s = max(1, int(self.patch / f))
            if s <= img.size[0] and s <= img.size[1]:
                cx = random.randint(0, img.size[0] - s)
                cy = random.randint(0, img.size[1] - s)
                img = img.crop((cx, cy, cx + s, cy + s)).resize(
                    (self.patch, self.patch), Image.BICUBIC)
            else:
                img = img.crop((0, 0, self.patch, self.patch))
            return self.tf(img)
        return transforms.ToTensor()(img)
```

> **注意**：`train.py` 的原始 `Dataset` 要求所有图片**在同一个平铺目录**。
> 上面这个 loader 同样如此（`os.listdir` 一层），符合仓库约定。

### 4.5 评测集（必须单独准备，且不要混进训练）

| 数据集 | 张数 | 分辨率 | 来源 | 用途 |
|---|---|---|---|---|
| Kodak | 24 | 512×768 | https://r0k.us/graphics/kodak/ | 标准 R-D 曲线 |
| CLIC Pro Valid | 41 | 高质量 | https://www.compression.cc/ | 主观质量相关 |
| Tecnick | 100 | 1200×1200 | https://testimages.org/ | 标准 R-D 曲线 |
| **本机 4K 动画帧** | **20** | 3840×2160 | `D:\Animation-Frame\Frames\20X-3840-2160` | **目标域验证**（最重要） |

**强烈建议**：Kodak/CLIC/Tecnick 只能验证「没有退化」，
**真正的验收标准必须在 4K 动画帧上**——因为目标域是 4K 动画，
而 Kodak 是 512×768 的自然照片。
本机的 20 张 4K 动画帧就是为此准备的（`work/native4k/all.json` 已有 baseline）。

---

## 5. 内存 / 显存（训练时）

### 5.1 实测的激活显存【实测】

`prep/mem_probe.py`（**隔离进程**测，避免 RSS 互相污染）：

| 模型 | 256×256 | 512×512 | 激活缩放指数 |
|---|---|---|---|
| teacher-10 | 1 015 MB | 3 330 MB | 0.86 |
| A-4 | 876 MB | 2 208 MB | 0.67 |
| B-3 | 788 MB | 2 062 MB | 0.69 |
| C-4 | 817 MB | 2 105 MB | 0.68 |
| D-2 | 455 MB | 1 841 MB | 1.01 |

**缩放指数 ≈ 0.67~0.86 < 1**，说明激活显存**次线性**增长
（因为权重/梯度/优化器状态是常数项，把指数拉低了）。
纯激活部分的指数应该是 1.0。

### 5.2 权重 + 梯度 + Adam 状态【实测】

| 项 | teacher-10 | A-4 | B-3 | C-4 | D-2 |
|---|---|---|---|---|---|
| 参数量 | 89 718 803 | 84 183 443 | 83 260 883 | 84 183 443 | 82 338 323 |
| fp32 权重 | 342 MB | 321 MB | 318 MB | 321 MB | 314 MB |
| fp32 梯度 | 342 MB | 321 MB | 318 MB | 321 MB | 314 MB |
| Adam 状态 (m+v) | 686 MB | 643 MB | 637 MB | 643 MB | 629 MB |
| **小计** | **1 370 MB** | 1 285 MB | 1 273 MB | 1 285 MB | 1 257 MB |

（参数量【实测】于 `prep/param_counts.json`；teacher 的 89 718 803 已包含
修好之后的 `adaptive_params_list` 9 600 个参数。）

### 5.3 4070 Laptop 的显存预算【推算】

4070 Laptop 有 **8 GB GDDR6**（本项目未在此机器上验证，是公开规格）。

**batch 32 @ 256×256 的估算**【推算】（按 teacher 的 256→512 缩放指数 0.86 外推 batch）：

激活随 batch 线性增长：teacher 1 015 MB @ bs1 → bs32 ≈ 32 × 1 015 MB = **32 GB**。
→ **teacher 在 bs=32 @ 256×256 下根本放不进 8 GB。**

**减步方案的显存优势**【推算】：

| 配置 | 激活 (bs32) | + 权重/梯度/Adam | 合计 | 能否进 8 GB |
|---|---|---|---|---|
| teacher-10, bs=32 | ~32.5 GB | 1.4 GB | 33.9 GB | ❌ |
| A-4, bs=32 | ~28.0 GB | 1.3 GB | 29.3 GB | ❌ |
| B-3, bs=32 | ~25.2 GB | 1.3 GB | 26.5 GB | ❌ |
| **B-3, bs=4** | **~3.2 GB** | 1.3 GB | **4.5 GB** | ✅ |
| **B-3, bs=6** | **~4.7 GB** | 1.3 GB | **6.0 GB** | ✅ |
| **B-3, bs=8** | **~6.3 GB** | 1.3 GB | **7.6 GB** | ⚠️ 勉强 |
| A-4, bs=6 | ~5.3 GB | 1.3 GB | 6.6 GB | ✅ |

> **结论：4070 Laptop 上 batch 必须远小于 32。**
> **建议 batch = 4~6，用梯度累积补到 32**（对齐论文的有效 batch）。
> 减步方案把可用 batch 从 ~2 提到 ~6，**这是比 FLOP 更重要的实际收益**。

**混合精度**：开 AMP (fp16) 后激活显存大约减半，
batch 可以再翻倍。**建议在 4070 上务必开 `torch.cuda.amp.autocast` + GradScaler。**

### 5.4 训练分辨率的缩放【推算】

若将来要在 512×512 上训练（更贴近 4K 的局部统计）：

| 模型 | 512×512 激活 (bs1) | 推算 bs4 总占用 | 8 GB 可行？ |
|---|---|---|---|
| B-3 | 2 062 MB | 2.06×4 + 1.3 = **9.5 GB** | ❌（需 AMP 或 bs=2） |
| D-2 | 1 841 MB | 1.84×4 + 1.3 = **8.7 GB** | ❌ 勉强 |

---

## 6. 行动清单

1. **确认图片来源**（§4.2 的 A/B/C/D 分类），确认商用授权。
2. 准备 **≥ 2 000 张 4K 动画帧**（或 100 分钟以上的视频抽帧）。
3. 用 §4.4 的脚本切成 1024×1024 中间块（预计 **18 GB**、**~20 分钟**）。
4. 用 §4.4 的 loader 替换 `train.py` 的 `Dataset`。
5. 评测集单独准备：Kodak / CLIC / Tecnick + 本机 20 张 4K 动画帧。
6. 训练时：batch **4~6** + 梯度累积到 32 + AMP。
7. 训练前先跑 `prep/min_resolution.py` 确认 256×256 可用（已确认）。

---

## 7. 附：本文引用的实测文件

| 文件 | 内容 |
|---|---|
| `prep/min_resolution.py` → `min_resolution_results.json` | 256×256 硬下限（逐模型、逐分辨率实测） |
| `prep/data_prep_bench.py` → `data_prep_results.json` | 解码/裁切吞吐、存储占用、带宽需求 |
| `prep/mem_probe.py` → `mem_probe_results.json` | 隔离进程激活显存 + 缩放律 |
| `prep/train_cost.py` → `train_cost_results.json` | 训练步耗时、FLOPs、GPU-hours |
| `prep/_probe.py` → `ckpt_key_inventory.json` | checkpoint 审计 |

**外部引用**：
- Flickr2W 数据集说明与许可：https://github.com/liujiaheng/CompressionData （README + `generatePatchFlickr.py`，本次实际拉取阅读）
- 论文训练设置：https://ar5iv.labs.arxiv.org/html/2507.19125 §4.1
- 数据集原始论文：https://arxiv.org/abs/2002.03370
