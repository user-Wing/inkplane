"""Explain exactly where the volume reduction comes from, using measured numbers."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.loads((ROOT / 'work' / 'native4k' / 'all.json').read_text())

W, H = 3840, 2160
r = d['083de90a97cd18c79b4f5811']
tot = r['bytes']
yb, zb = r['y_bytes'], r['z_bytes']
ab = r['aom_at_vmaf']
lw, lh = W // 16, H // 16

print('=== 原生 4K 码流构成 (083de90a97cd18c79b4f5811) ===')
print(f'总字节            {tot:>10,} B   ({tot * 8 / (W * H):.4f} bpp @ 4K)')
print(f'  y 主隐变量流     {yb:>10,} B   ({100 * yb / tot:.1f}%)')
print(f'  z 超先验流       {zb:>10,} B   ({100 * zb / tot:.1f}%)')
print()
print(f'隐变量栅格         {lw}x{lh} = {lw * lh:,} 个位置 × 320 通道')
print(f'                   每个 16x16 像素块 -> 320 个量化系数')
print(f'  实际比特/隐变量样本  {yb * 8 / (lw * lh * 320):.3f} bit')
print(f'                    （绝大多数系数被量化为 0，由 rANS 压掉）')
print()
print(f'AOM p4 等质        {ab:>10,.0f} B')
print(f'比值               {tot / ab:>10.3f}x')
print()
print('=== 体积降低的机制 ===')
print('分辨率完全保留：码流覆盖完整 3840x2160 栅格，解码端不做任何重采样。')
print()
print('降低来自「换了表示」，不是「降了分辨率」：')
print('  1. 分析变换 g_a（12 层卷积+注意力）把 4K 像素映射到 1/16 分辨率、320 通道的隐变量')
print('  2. 超先验 z + 3 级分级上下文（s1/s2/s3，共 10 步）逐组估计每个隐变量系数的概率分布')
print('  3. 量化后的整数系数用 rANS 按估计分布做熵编码')
print('  4. 合成变换 g_s 把解码出的隐变量重建回完整 4K 像素')
print()
print('与 AOM 的差别：')
print('  AOM = 手写线性变换(DCT) + 块内/帧内预测 + 手工设计语法 + 手工 CDF')
print('  HPCM = 端到端学习的非线性变换 + 学习的条件概率模型')
print('  学习式模型在插画这类「结构性强、大片平滑、线条锐利」的内容上，')
print('  能用更少的比特描述同样的结构，所以同质体积更小。')

# Now the key comparison table across the two resolutions actually measured
print()
print('=== 两种做法必须区分开 ===')
print()
print('A) 半分辨率编码 + 解码后上采样（我上一轮报的 0.509x）')
print('   分辨率：3840x2160 -> 编码 1920x1080 -> 解码上采样回 3840x2160')
print('   问题  ：交付分辨率名义上仍是 4K，但真实高频细节由 Lanczos 插值产生，不是重建出来的')
print('   指标  ：VMAF v1 在 1080p 视口评分，看不见真 4K 细节差异，所以数字偏好这条路径')
print()
print('B) 原生 4K 编码（本轮补充，务必用这个）')
print('   分辨率：3840x2160 直接编码 -> 解码 3840x2160，全程无重采样')
print('   代价  ：单图编码约 55 s、解码约 53 s（CPU），比半分辨率慢约 1.6x')
print()
print(f'单图对照（083de90a，VMAF 93.46 附近）：原生 4K {tot:,} B vs AOM {ab:,.0f} B = {tot/ab:.3f}x')
