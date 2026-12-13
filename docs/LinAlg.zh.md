# InkPlane LinAlg 便携版

## 使用方法

1. 将 Windows x64 ZIP 完整解压到可写目录。保留程序旁的 `agility/D3D12Core.dll`，有 `neural` 目录时也请保留其内部文件。无需注册 DLL、覆盖系统文件或安装 CUDA。
2. 用 `ipl.exe` 时可直接拖入图片。附有 `InkPlane.exe` 的完整包可在界面选择无损、l1、自动设备。完整包读取常见图片还需配置外部 FFmpeg 和同目录的 ffprobe，独立 `ipl.exe` 无此依赖。
3. 先用一张不超过 3840×2160 的普通 RGB PNG 做单图检查。以下命令在解压目录的 PowerShell 中运行，输出文件名需未被占用。

```powershell
.\ipl.exe --help
.\ipl.exe -p l1 --backend linalg test.png check.ipl
.\ipl.exe -d check.ipl check.png
.\ipl.exe -p l1 --backend auto image1.png image2.png
```

检查控制台的 `D3D12 Gram: LinAlg`。双显卡可加 `--adapter 4070` 指定名称片段。强制单图 LinAlg 遇到不支持的设备会报错。完整包可另运行 `.\ipl-image.exe -devices` 查看可用设备，最终以实际编码日志为准。

无损 l1、mmax 在适用时用 LinAlg 做矩阵拟合，l2、l3 和无损解码走 CPU。自动或 LinAlg 批量编码首次遇到该后端失败后，同批后续文件优先走 Vulkan。若 Vulkan 也不可用，则继续尝试其他后端。重新启动一批任务会重新判断，便于换卡或更新驱动后恢复。Vulkan 运行库来自显卡驱动。

## 系统与硬件

- Windows x64，处理器支持 AVX2，神经路径另需 FMA、F16C。建议使用已更新的 Windows 11 和适配下表的驱动。
- 包内使用 DirectX 12 Agility SDK 1.621.0。按 [Microsoft 加载要求](https://devblogs.microsoft.com/directx/gettingstarted-dx12agility/)，Windows 10 1909 需 18363.1350 或更新修订，2004 需 19041.789 或更新修订，20H2 需 19042.789 或更新修订，后续版本支持加载。驱动有独立系统要求，请取两者交集。
- 运行时还要通过 `D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT` Tier 1.0 检查，并能创建 Shader Model 6.10 管线。仅有 DirectX 12 或成功加载 DLL 仍可能回退。

下表按 [Microsoft Agility SDK 1.621 与 SM 6.10 的 LinAlg 一栏](https://devblogs.microsoft.com/directx/agility-sdk-1-621-retail-and-shader-model-6-10/) 整理。版本为厂商公布的对应驱动示例，其他版本请以设备探测结果为准。

| 厂商 | 公布支持的系列 | 驱动参考 |
|---|---|---|
| NVIDIA | RTX 系列，需支持此功能的开发者驱动 | Microsoft 表中链接的 635.05，下载可能需要 NVIDIA 开发者登录 |
| AMD | Radeon RX 9000 系列 | [Agility SDK Retail Edition 26.20.12.04](https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-MS-AGILITY-SDK-26-20-12-04.html)，Windows 11 21H2 起或满足上述条件的 Windows 10 |
| Intel | Arc B 系列、Core Ultra 200V / Series 3、Core Series 3 | [Beta Feature Driver 32.0.101.9261](https://www.intel.com/content/www/us/en/download/934191/Intel-Graphics-Beta-Feature-Driver.html)，Windows 11 |
| Qualcomm | 微软表中标为后续驱动计划支持 | 此包仅面向 x64 |

压缩包不含显卡驱动。请按设备型号选择厂商驱动。出现 `D3D12 LinAlg unavailable` 时，检查解压目录、系统补丁、显卡和驱动版本，或使用 `--backend vulkan`。无可用 GPU 时可用 `--backend cpu`。
