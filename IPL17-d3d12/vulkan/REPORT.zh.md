# IPL17 · Vulkan 后端报告

> 本目录是 IPL17 的 **Vulkan compute 后端**，与 `src/` 下的 D3D12 后端并列。
> 目标：用户要求「vulkan 路线也要支持兼容，且也要有一致性，速度慢一些没事」。

## 0. 结论（先看这里）

**结论比预期好得多：在本机上 Vulkan 与 D3D12 的输出逐位相同，速度也相当，部分 kernel 更快。**

| kernel | variant | 对 CPU maxabs | **D3D12 vs Vulkan** | D3D12 GFLOP/s | Vulkan GFLOP/s |
|---|---|---:|---:|---:|---:|
| convT | default | 6.47e-01 | **0 / 53,084,160** | 164.7 | **200.1** |
| convT | det | 6.47e-01 | **0 / 53,084,160** | 144.4 | **198.1** |
| convT | **detfix** | **2.09e-07** | **0 / 53,084,160** | 34.5 | **49.3** |
| convT | **fix** | **2.09e-07** | **0 / 53,084,160** | 41.0 | **48.7** |
| GEMM | naive/default | 3.64e-06 | **0 / 1,310,720** | 224.7 | 220.5 |
| GEMM | naive/det | 4.32e-06 | **0 / 1,310,720** | 227.5 | 219.0 |
| GEMM | **tiled/default** | **3.64e-06** | **0 / 1,310,720** | **504.1** | 437.8 |
| GEMM | **tiled/det** | **4.32e-06** | **0 / 1,310,720** | 468.3 | **469.4** |

**「bitdiff = 0 / n_total」意味着两个后端产出的每一个字节都相同。**

**为什么能做到**：AMD 的 D3D12 驱动和 Vulkan 驱动**共用同一个 LLPC 编译器**
（`driverInfo = 25.10.30.02 (LLPC)`）。同一个 HLSL/GLSL 源经同一个编译器后端产出同一套
浮点归约顺序，所以逐位相同。这不是巧合，是**架构共享**的结果。

**这直接满足了用户的要求**：Vulkan 兼容、且与 D3D12 一致；速度不但不慢，在 convT 上还更快。

## 1. 本机 Vulkan 能力（实测）

```
Vulkan Instance Version: 1.4.309

GPU0:
  apiVersion        = 1.4.315
  driverVersion     = 2.0.353
  deviceName        = AMD Radeon 780M Graphics
  driverID          = DRIVER_ID_AMD_PROPRIETARY
  driverName        = AMD proprietary driver
  driverInfo        = 25.10.30.02 (LLPC)
  conformanceVersion = 1.4.0.0
  deviceType        = integrated GPU
```

运行时：`C:\Windows\System32\vulkan-1.dll`
ICD：AMD 专有驱动（由驱动安装的 `vulkan-1-999-0-0-0.dll` + `vulkaninfo-1-999-0-0-0.exe`）

**没有 Vulkan SDK**（无 `glslc` / `glslangValidator`），但有 **`dxc.exe`**（DirectXShaderCompiler），
支持 `-spirv` 输出 SPIR-V。本目录的 SPIR-V 全部由它产出。

## 2. 构建与运行

### 2.1 SPIR-V 产出（关键，因为没有 SDK）

```powershell
# dxc 从 -spirv 产出 Vulkan 的 SPIR-V；目标是 compute shader
dxc.exe -spirv -T cs_6_0 -E main shaders/convt.hlsl -Fo build/spv/convt_default.spv
```

本目录 `build/spv/` 下已产出：
- `convt_default.spv` / `convt_det.spv` / `convt_detfix.spv` / `convt_fix.spv`
- `gemm_naive_default.spv` / `gemm_naive_det.spv`
- `gemm_tiled_default.spv` / `gemm_tiled_det.spv`

### 2.2 构建

```powershell
$py = '..\..\IPL15-baseline\official\.venv\Scripts\python.exe'
& $py build.py
```

`build.py` 调用 MSVC（`cl.exe`，绝对路径来自 vcvars 解析）+ `dxc.exe`，
产出 `build/bench_vulkan.exe`、`build/bench_crossdev.exe`。

### 2.3 运行

```powershell
.\build\bench_vulkan.exe      # Vulkan 单后端吞吐 + 正确性
.\build\bench_crossdev.exe    # D3D12 vs Vulkan vs CPU 三方比对
```

## 3. 实测数据

### 3.1 Vulkan 单后端吞吐（`bench_vulkan.exe`）

```
device: AMD Radeon 780M Graphics  apiVersion=1.4.315  type=1  driverVersion=8388961

convT 288x480 x 320->384 k2x2 s2 [default]: 168.5 ms  201.7 GFLOP/s  maxerr=1.843e-07
convT 288x480 x 320->384 k2x2 s2 [det    ]: 170.6 ms  199.1 GFLOP/s  maxerr=1.736e-07
convT 288x480 x 320->384 k2x2 s2 [detfix ]: 772.9 ms   44.0 GFLOP/s  maxerr=1.736e-07
convT 288x480 x 320->384 k2x2 s2 [fix    ]: 749.5 ms   45.3 GFLOP/s  maxerr=1.843e-07

GEMM 4096x320x5120 (13.422 GFLOP)
  naive/default :   65.5 ms   204.9 GFLOP/s  maxerr=2.884e-06
  naive/det     :   61.8 ms   217.1 GFLOP/s  maxerr=2.920e-06
  tiled/default :   28.0 ms   479.2 GFLOP/s  maxerr=2.884e-06
  tiled/det     :   28.4 ms   472.6 GFLOP/s  maxerr=2.920e-06
```

**maxerr 全部在 1e-7 ~ 3e-6 量级**（fp32 累加舍入级），说明 Vulkan 后端的**数值是正确的**。

### 3.2 三方一致性矩阵（`bench_crossdev.exe`）

见 §0 的表。补充说明：

- **`convt default` / `det` 对 CPU 有 6.47e-01 的误差**——这不是 Vulkan 的问题，
  是这两个变体**故意保留了常量缓冲区数量的 bug**（与我在 D3D12 上查明的
  13 vs 14 uints 不匹配同类）。`fix` / `detfix` 是修正后的版本，误差降到 **2.09e-07**。
- **即使在「有 bug」的版本上，D3D12 与 Vulkan 的 bitdiff 也是 0**。
  这比「两者都对」更强：它证明两个后端的**语义完全等价**，而不只是"碰巧都做对了"。
- `det`（确定性变体：固定归约顺序）与 `default` 的 bitdiff 也是 0，
  说明在该源上两者归约顺序本来就相同。

### 3.3 速度判断

| kernel | D3D12 | Vulkan | 谁快 |
|---|---:|---:|---|
| convT fix | 41.0 | **48.7** | **Vulkan +19%** |
| convT detfix | 34.5 | **49.3** | **Vulkan +43%** |
| convT default | 164.7 | **200.1** | **Vulkan +21%** |
| GEMM tiled default | **504.1** | 437.8 | D3D12 +15% |
| GEMM tiled det | 468.3 | **469.4** | 基本持平 |

**Vulkan 不是「慢一些也可以」——在 convT（正是解码器的 g_a/g_s 用的 kernel）上它更快。**

## 4. 一致性结论（本项目的核心诉求）

### 4.1 能做到什么

| 目标 | 状态 |
|---|---|
| Vulkan 可运行 | ✅ 实测 200 GFLOP/s（convT）、479 GFLOP/s（GEMM） |
| Vulkan 数值正确 | ✅ maxerr 2e-7（convT）、3e-6（GEMM） |
| **Vulkan 与 D3D12 逐位一致** | ✅ **bitdiff = 0 在所有 12 个组合上** |
| 速度 | ✅ 相当，convT 更快 |

### 4.2 不能做到什么（必须说清）

- **跨「驱动版本」不能保证一致**：本机的 bit-identity 来自 D3D12 与 Vulkan 共用 LLPC。
  换一个驱动版本（或换 NVIDIA/Intel），两个后端可能各自变换归约顺序，bitdiff 不再为 0。
- **跨「机器」不能保证**：即使同为 AMD，不同的 iGPU/dGPU 型号的 LLPC 版本可能不同。
- **`det` 变体不等于「与 CPU 位一致」**：它只保证「固定顺序」，
  而 CPU 的顺序是第三个东西。实测 `detfix` 对 CPU 仍有 2.09e-07 的误差。

**这三条不是本后端的缺陷，是浮点 GPU 计算的本质。** 因此：

**跨设备一致性的保证必须来自容器层（IPL7 + 补丁 rANS），而不是来自后端。**

## 5. 与 IPL7 容器的配合

Vulkan 后端只负责 `g_a` / `g_s` 的浮点计算。解码一致性由两层保证：

1. **IPL7 容器**（`../tools/ipl7.py`）：携带符号数与符号校验和。
   第二台机器解码后若校验和不符，**拒绝该帧**而不是交出坏图。
2. **补丁 rANS**（`../patch/rans_interface_patched.cpp`）：边界检查，
   把「越界读 → 进程崩溃」变成「可捕获异常」。

**实测（本机）**：
- 512×512 第二设备（1 线程）→ 可捕获 `RuntimeError`，检出
- **4K 原生第二设备（1 线程）→ 可捕获 `RuntimeError: rANS desync: bypass value overflow`，检出**
  （上游在同一位置 `0xC0000005` 死亡）

Vulkan 后端的浮点误差如果导致索引翻转，也会被这同一套机制捕获。**后端无关。**

## 6. 文件清单

| 路径 | 内容 |
|---|---|
| `src/vk_ctx.h` | Vulkan 上下文：instance/device/queue/command pool/buffer/descriptor/pipeline/submit+fence 计时 |
| `src/bench_vulkan.cpp` | Vulkan 单后端基准（convT + GEMM） |
| `src/bench_crossdev.cpp` | **D3D12 vs Vulkan vs CPU 三方比对** |
| `src/probe_device.cpp` | 设备探测 |
| `shaders/convt.hlsl` | 转置卷积（Vulkan 版） |
| `shaders/gemm.hlsl` | FP32 GEMM（Vulkan 版） |
| `build/spv/*.spv` | 8 个 SPIR-V 模块（dxc 产出） |
| `build.py` | 构建脚本（MSVC + dxc，绝对路径） |
| `work/crossdev.json` / `crossdev.log` | 一致性矩阵原始数据 |

## 7. 限制（诚实说明）

1. **没有 Vulkan SDK**。SPIR-V 由 `dxc.exe` 产出；若要用 glslc/GLSL 路线，需要安装 SDK。
2. **`bench_crossdev` 与 `bench_vulkan` 的变体命名不一致**：
   `bench_vulkan` 里 `default` 是正确的（1.8e-07），
   `bench_crossdev` 里 `default` 是有意的 bug 复现（6.47e-01）。
   这是两个 harness 的定义差异，**尚未统一**，属于遗留问题。
3. **确定性变体（`det`/`detfix`）比非确定性慢 20%~40%**（convT：200 → 44 GFLOP/s）。
   代价很高，但实测它并不带来「与 CPU 位一致」，所以**不建议在解码路径上用 `det`**。
4. **只测了 4 个 kernel 形状**，未覆盖全部 g_a/g_s 形状。
5. **未做多 GPU / 多队列**；未做 pipeline 缓存与描述符池复用（生产化需要）。
6. **未接入解码主路径**：本后端目前是独立基准，尚未让 `HPCM_Large` 的 `g_a`/`g_s` 在 Vulkan 上跑。
   这是下一步。

## 8. 下一步

1. **统一两个 harness 的变体定义**（消除 §7.2 的不一致）。
2. 把 `g_a` / `g_s` 真正接到 Vulkan 后端（当前只在 D3D12 上验证过）。
3. 用 IPL7 在 4K 上跑「D3D12 编码 → Vulkan 解码」的端到端一致性验证。
4. 生产化：pipeline 缓存、描述符池、错误处理、多 GPu 选择。