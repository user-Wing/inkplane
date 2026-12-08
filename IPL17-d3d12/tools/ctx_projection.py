"""What would cutting context steps actually save? Arithmetic on measured per-step costs.

Measured at native 4K (one image, tools/ctx_step_timing.py):
    s1 (latent/4, 2 steps)   2.49 s
    s2 (latent/2, 3 steps)   2.37 s
    s3 (latent,   6 steps)  30.79 s   -> 5.13 s per step
    context total           35.65 s  (encode side)

Decode mirrors this, so the round trip pays it twice: 71.3 s of 109 s.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.loads((ROOT / 'work' / 'ctx-steps' / '083de90a97cd18c79b4f5811' / 'steps.json').read_text())
T = d['stages']
enc_ctx = d['context_total']
s3_step = d['s3_per_step']
ga = T['g_a']
gs = 18.97          # measured g_s at 4K
h = T['h_a_h_s']
rans = 1.54
dec_h = 0.79
# decode-side context: assume symmetric with encode (measured round trip implies this)
dec_ctx = enc_ctx

fixed = ga + gs + h + rans + dec_h
total_now = fixed + enc_ctx + dec_ctx
AOM = 2.56

print('=== 原生 4K 单图耗时（实测）===')
print(f'  g_a                    {ga:6.2f} s')
print(f'  h_a/h_s                {h:6.2f} s')
print(f'  上下文 编码             {enc_ctx:6.2f} s   (s1 2.49 + s2 2.37 + s3 30.79)')
print(f'  rANS 编码              {rans:6.2f} s')
print(f'  上下文 解码             {dec_ctx:6.2f} s')
print(f'  g_s                    {gs:6.2f} s')
print(f'  dec_hyper              {dec_h:6.2f} s')
print(f'  ---- 合计              {total_now:6.2f} s')
print(f'  AOM p4                 {AOM:6.2f} s  (慢 {total_now/AOM:.1f}x)')
print()
print(f'  其中 s3 的 6 步 = {s3_step*6:.2f} s，占编码侧上下文的 {100*s3_step*6/enc_ctx:.0f}%，')
print(f'  占往返的 {100*s3_step*6*2/total_now:.0f}%（编+解两侧）。')
print()

print('=== 削减 s3 步数的推算（其余不变，上下文按侧对称计）===')
print(f'{"s3 步数":>8}{"编码上下文":>12}{"往返合计":>11}{"vs AOM":>9}{"相对现状":>10}')
base_s12 = T['s1_2steps'] + T['s2_3steps']
for n in (6, 5, 4, 3, 2, 1, 0):
    ctx = base_s12 + s3_step * n
    tot = fixed + ctx * 2
    print(f'{n:>8}{ctx:>12.2f}{tot:>11.2f}{tot/AOM:>8.1f}x{total_now/tot:>9.2f}x')
print()
print('注意：这是「速度」的推算，不含体积代价。')
print('FRAPPE 实测给出了体积代价的量级：上下文全去掉，体积从 0.58x 劣化到 3.35x。')
print()

print('=== 即使 s3 全砍掉，还剩什么 ===')
print(f'  固定成本（g_a+g_s+h+rans+dec_hyper）= {fixed:.2f} s')
print(f'  其中 g_a {ga:.1f}s + g_s {gs:.1f}s = {ga+gs:.1f}s 占 {100*(ga+gs)/fixed:.0f}%')
print(f'  => 砍掉全部上下文后，往返约 {fixed+base_s12*2:.1f}s，仍是 AOM 的 {(fixed+base_s12*2)/AOM:.1f}x 慢。')
print('     此时唯一剩下的杠杆就是 GPU 化那两个变换。')
