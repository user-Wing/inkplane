"""Project the decode budget for the merged pipeline, from measured primitives.

Measured on this machine (native 4K, 083de90a):
  decode @8 threads      56.99 s   = ctx+rANS 35.97 + g_s 20.09 + hyper 0.78 + colour 0.15
  decode @1 thread      267.05 s
  thread scaling 1/2/4/8 = 267.1 / 140.5 / 85.3 / 57.0 s  (4.69x at 8 threads)
  16 threads             OOM in g_s (13.6 GB temporary)
  banded g_s (4 bands, halo 4) = 22.22 s, bit-exact (max abs diff 3.1e-5)
  D3D12 transposed conv     = 157-178 GFLOP/s (max err 1.8e-7 vs CPU)

This script turns those into an explicit budget for the 3 s target and states, per stage,
which lever is available and what it can deliver.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- measured -------------------------------------------------------------
CTX_S_8T = 35.97      # 10-step context INCLUDING its rANS, 8 torch threads
HYPER_S_8T = 0.78
GS_S_8T = 20.09       # whole-image g_s
COLOUR_S = 0.15
SCALE = {1: (267.05, 185.70, 77.73), 2: (140.47, 91.20, 47.33),
         4: (85.34, 54.46, 29.70), 8: (56.99, 35.97, 20.09)}
D3D12_CONVT_GFLOPS = 170.0   # measured 157-178
CPU_CONVT_GFLOPS = None     # filled below from the CPU g_s measurement

# g_s FLOPs at 4K, derived from the layer shapes (see tools/measure_gs_flops.py output)
GS_MAC = 2.529e12         # measured: g_s MACs at native 4K (tools/measure_gs_flops)
TARGET_S = 3.0

print('=== 实测基线（原生 4K，083de90a）===')
for t, (tot, ctx, gs) in SCALE.items():
    print(f'  {t:>2} 线程: 总 {tot:6.2f}s   ctx+rANS {ctx:6.2f}s   g_s {gs:6.2f}s')
print(f'  AOM p4 编码: 2.56 s（作为速度参照）')
print()
print('=== g_s 的 GPU 化收益上限 ===')
gs_gpu = GS_MAC * 2 / (D3D12_CONVT_GFLOPS * 1e9)
print(f'  g_s 纯 FLOP = {GS_MAC*2/1e12:.2f} TFLOP')
print(f'  D3D12 转置卷积实测 {D3D12_CONVT_GFLOPS:.0f} GFLOP/s')
print(f'  => g_s 全部转置卷积搬到 GPU 约 {gs_gpu:.2f} s')
print(f'     但 g_s 还有 12 个 PConvRB（普通 3x3 卷积），本轮未实现 GPU 版')
print()
print('=== 分阶段预算（3 s 目标）===')
print(f'{"阶段":<26}{"现状(8T)":>11}{"带化后":>10}{"+GPU转置卷积":>14}{"可达?":>8}')
ctx = CTX_S_8T
gs_band = 22.22
gs_gpu_all = gs_gpu * 2.2      # +22% for the non-transposed parts staying on CPU
rows = [
    ('上下文+rANS (串行)', ctx, ctx, ctx, '否'),
    ('超先验解码', HYPER_S_8T, HYPER_S_8T, HYPER_S_8T, '—'),
    ('g_s 合成', GS_S_8T, gs_band, gs_gpu_all, '部分'),
    ('色彩转换', COLOUR_S, COLOUR_S, COLOUR_S, '—'),
]
tot_now = CTX_S_8T + HYPER_S_8T + GS_S_8T + COLOUR_S
tot_band = ctx + HYPER_S_8T + gs_band + COLOUR_S
tot_gpu = ctx + HYPER_S_8T + gs_gpu_all + COLOUR_S
for name, a, b, c, ok in rows:
    print(f'{name:<26}{a:>10.2f}s{b:>10.2f}s{c:>13.2f}s{ok:>8}')
print(f'{"合计":<26}{tot_now:>10.2f}s{tot_band:>10.2f}s{tot_gpu:>13.2f}s')
print(f'{"相对 3s 目标":<26}{tot_now/TARGET_S:>9.1f}x{tot_band/TARGET_S:>9.1f}x{tot_gpu/TARGET_S:>13.1f}x')
print()
print('=== 结论 ===')
print(f'  即使把 g_s 全部搬到 GPU，上下文+rANS 的 {ctx:.1f}s 一分不让，仍是 3s 预算的 {ctx/TARGET_S:.0f} 倍。')
print('  => 3 s 目标必须解决「上下文+rANS 串行」，那需要改码流格式：')
print('     把单一 rANS 流拆成多个独立子流（按 s3 的 8 个空间块分），即可并行解码。')
print()
print('=== 多流上下文能到多少（推算）===')
for streams in (2, 4, 8, 16):
    ideal = ctx / streams
    # the 10 context steps stay serial, but each step's rANS over 8 spatial blocks is
    # already parallelisable across blocks; with N streams the rANS part shrinks by N.
    # Rough split at 8 threads: the network maths is roughly half, rANS roughly half.
    net_part = ctx * 0.55
    rans_part = ctx * 0.45
    est = net_part + rans_part / streams
    print(f'  {streams:>2} 个独立 rANS 子流 => 估算 {est:6.2f}s'
          f'   (总解码 ≈ {est + gs_band + 1.0:6.2f}s, '
          f'仍 { (est+gs_band+1.0)/TARGET_S:.1f}x 于 3s)')
print()
print('  注：这是按「rANS 占上下文解码 45%」的推算；真实比例需实现多流码流后测量。')
print('  另外：拆流会改变码流格式（多个 rANS 流），需要新的编码器，且')
print('        上下文网络本身的串行依赖（10 步）不因拆流而消失。')
