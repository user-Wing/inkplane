# IPL 静态图片存储能力对照

范围为 InkPlane-Merge 当前工作树的静态图入口、容器和导出。以下为规范与源码审查，未运行样片。建议项均未实现或尚未打通。透明度按已完成处理。

**建议优先保证一张照片转成 IPL 后，朝向、颜色、拍摄时间和作者信息仍然可信。** 对收藏者，另一个关键问题是删掉源文件以后能否恢复原件。现有 RGB 无损只承诺指定解码路径下的像素，不能据此删除原件。

## 现有能力与断点

| 场景 | 项目证据 | 实际边界 |
|---|---|---|
| 竖拍、镜像 | [FFmpeg 入口](../../image_io.py) 使用 -noautorotate，[JXL 入口](../../src/ipl_jxl.cpp) 使用 KeepOrientation，向上只报告宽高和位深 | 两条路径保留存储方向，缺少对应的显示变换，竖拍可能横显。不能推断其他入口行为相同 |
| 色彩 | [图片转换](../../ipl_color.py) 按 SDR sRGB、D65、全范围和居中色度处理。[底层规范 §2](../SPEC.zh.md) 已有部分矩阵和传递标识。[旧接口](../../src/image_front.cpp) 有 ICC 参数，[探测器](../../ipl_info.py) 识别旧 ICL1 的 ICC 长度 | [当前图片说明](../image.zh.md) 明确不迁移 ICC、EXIF 和 HDR 元数据。底层有字段不保证 CLI、GUI 和 PNG 输出能还原显示效果 |
| 预览、大图与完整性 | [IPF1](../../ipl_frame.py) 和 [IPG2](../../progressive.py) 有分块、可选前置预览和记录 CRC。另有全解码时生成的缩略图 | 已能提前看图。顺序记录仍需定位，缺少面向任意矩形的统一索引和读取接口。CRC 能发现意外损坏，不能证明作者身份 |
| JPEG 收藏 | [图片说明](../image.zh.md) 说明 l1、mmax 的 RGB8 参考解码条件 | 利用 JPEG 系数并校正像素，仍不保证原 JPEG 文件逐字节复原 |

## 成熟格式解决了哪些问题

| 参照 | 值得借鉴 | IPL 应如何取舍 |
|---|---|---|
| [JPEG XL 图像头](https://libjxl.readthedocs.io/en/latest/api_metadata.html)及[编码接口](https://github.com/libjxl/libjxl/blob/main/lib/include/jxl/encode.h) | 八种方向、预览、浮点样本、深度和专色等额外通道，容器可带 Exif、XMP、JUMBF。符合条件的 JPEG 可附重建信息 | 优先学显示属性和附属数据分离。原 JPEG 重建单列归档能力。无需为静态图引入动画时间轴 |
| [WebP RIFF](https://developers.google.com/speed/webp/docs/riff_container) | ICCP、EXIF、XMP 分块，定义未知块处理 | 所有编码模式共用同一套图片属性，允许跳过可选块，管理标签可独立修改 |
| [PNG 第三版](https://www.w3.org/TR/png-3/) | iCCP、sRGB、cICP、mDCv、cLLi、eXIf、pHYs、iTXt | 除颜色和 HDR 外，还要考虑打印密度、非方形像素、中文文本。先把 IPL 到 PNG 的输出映射说清楚 |
| [AVIF 与 HEIF 的 tmap](https://aomediacodec.github.io/av1-avif/) | 基础图和增益图关联，支持按目标显示能力呈现 | HDR 照片需要保存基础图、增益图和解释参数，明确只支持 SDR 时显示哪张。单独存一张灰图不够 |
| [OpenEXR](https://openexr.com/en/latest/TechnicalIntroduction.html) | 浮点、多通道、分块随机读取和多级分辨率 | 巨图先做块偏移索引，测局部读取后再决定是否增加多级图。线性浮点和多通道留给专业制作需求 |
| [IPTC Photo Metadata](https://www.iptc.org/std/photometadata/specification/IPTC-PhotoMetadata) | 作者、版权、说明、关键词等可映射到 XMP | 先复用标准字段。对于旧 IPTC IIM，记录是否已映射，避免覆盖同名但不同值的 XMP 字段 |

### 相机 RAW 的存储能力

- **Adobe DNG** 可保存马赛克采样，也可保存去马赛克后的线性图像。后者无法逆推出原始马赛克。转换还可能丢失厂商私有元数据，归档时可选择嵌入原始 RAW 文件。[Adobe DNG Converter 说明](https://helpx.adobe.com/camera-raw/desktop/dng-and-file-formats/adobe-dng-converter.html)
- **尼康 D850 NEF** 提供 12 位和 14 位记录，压缩可选不压缩、可逆或不可逆。尼康给出的文件体积降幅分别约为可逆 20%～40%、不可逆 35%～55%，仅适用于该机型的说明场景。[D850 记录设置](https://onlinemanual.nikonimglib.com/d850/en/18_menu_guide_03_11.html)
- **佳能 EOS R5** 的 Compact RAW（C-RAW）比常规 RAW 文件更小。仅凭这一点无法判定两者解码后的采样值逐点一致。[EOS R5 画质设置](https://cam.start.canon/en/C003/manual/html/UG-03_Shooting-1_0030.html)


真正影响再显影的是采样的含义。以 DNG 为例，需要区分 CFA 排列、有效区域与默认裁切、黑白电平、拍摄白平衡和相机颜色矩阵。相同的 14 位数组用不同参数显影会得到不同的图。参见 [Adobe DNG 规范入口](https://www.adobe.com/support/downloads/dng/dng_sdk.html)和 [Exiv2 标签实现](https://github.com/Exiv2/exiv2/blob/main/src/tags_int.cpp)。

[Camera Raw](https://helpx.adobe.com/camera-raw/using/camera-raw-settings.html) 还能把显影设置放在同名 XMP 旁车文件内。若只保存成片，建议保留可追溯的来源及配方，明确它们已应用，避免二次显影。若目标是日后重做白平衡和降噪，应保留原 RAW 和旁车，或另立原生 RAW 规范。嵌入原件的全部字节要计入体积。

## 推荐顺序与验收

### 第一批 · 显示正确、资料可保留

1. **方向**。统一存储宽高和显示宽高，八种旋转与镜像只执行一次。原色无损保留采样顺序，预览应用变换。导出已转正的 PNG 时清除旧方向，同时检查 Exif 和 XMP。用四角不同色的非方图覆盖八种方向，比较缩略图、全图和另存结果。
2. **颜色**。区分源文件配置和实际输出像素配置。原样 RGB 保留匹配的 ICC，转换后的像素写目标配置。原色、传递、矩阵、范围和色度位置要能明确表达，冲突按源格式规则解析。用 sRGB、Display P3、Adobe RGB 和无标签图片验证，分别检查像素哈希、配置及色彩管理后的显示结果。暂不支持的 HDR 输入要提示，避免静默当 SDR 处理。
3. **照片资料和隐私**。保存 Exif 拍摄时间及偏移、机身、镜头、曝光、ISO，XMP 评分、说明、作者、关键词和版权，以及有单位的分辨率。归档模式保留原块，明确哪些仅能原样提取。分享模式仅输出许可字段，去除 GPS、序列号、私有块和旧缩略图。检查多处重复定位信息、中文、未知 MakerNote 和裁剪前预览泄露。
4. **可检查和可导出**。读取基本信息无需解像素，能列出块类型、大小和未迁移项目。分别验证普通图片 CLI、便携版、GUI 另存。目标格式装不下的内容给出清单，可另存旁车。只改评分后，应能验证图像负载逐字节未变。

### 第二批 · 按用途拆开验收

- **HDR 与手机摄影**。先验证 PQ、HLG 的信号解释和输出，再做增益图。用同一照片检查 SDR 回退与 HDR 呈现。深度、分割蒙版和专色需要类型、尺寸、对齐关系与单位，按实际需求引入。
- **巨图浏览**。按矩形查块，对比局部解码与整图裁切，记录实际读取字节、首屏时间和峰值内存。检查跨块滤镜边界。
- **原件归档**。JPEG 重建逐文件比 SHA-256，无法重建时显式报告。RAW 分别验证采样、显影参数和原文件字节，三者独立声明。若只是把原件打包，单独报告额外开销。

## 最小容器改动建议

IPF1 和 IPG2 的完整解码都检查尾随数据，直接追加 Exif 会导致旧读器报错。建议有扩展时使用带新标识的外层容器，原编码负载保持原样。无扩展且沿用现有语义时继续写旧格式。新工具读旧包，旧工具遇到新包明确提示升级。

把方向和颜色等必要信息放在前部，保留前缀预览能力。大块资料按偏移读取，单独校验。可选未知块允许跳过，影响正确解码的未知必要块应拒绝。限制块数、长度、解压后总量，测试截断、重叠、重复和损坏。图片已修改时，旧缩略图、尺寸、方向和来源签名都需重新判定有效性。

比较压缩率时同时列出像素负载、显示属性、描述资料、预览与辅助图、原件和文件总长。只有保留范围相同的结果才直接比较总长。
