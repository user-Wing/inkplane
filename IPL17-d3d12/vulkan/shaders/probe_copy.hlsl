// UBO visibility probe.
//
// PROBE_MODE:
//   0  out[i] = in[i]*2 + 1                     (uses the UBO bound as p_n)
//   1  out[dtid.x] = dtid.x + 1000              (SV_DispatchThreadID)
//   2  out[gid.x*64 + gtid.x] = gid.x*64+gtid.x + 1000   (SV_GroupID + SV_GroupThreadID)
//   3  out[i] = (float)p_n                      (write the UBO value itself)
#ifdef VK_VULKAN
[[vk::binding(0, 0)]] ByteAddressBuffer g_in : register(t0);
[[vk::binding(1, 0)]] ByteAddressBuffer g_wt : register(t1);
[[vk::binding(2, 0)]] RWByteAddressBuffer g_out : register(u0);
[[vk::binding(3, 0)]] cbuffer Params : register(b0) {
#else
Buffer<float> g_in : register(t0);
Buffer<float> g_wt : register(t1);
RWBuffer<float> g_out : register(u0);
cbuffer Params : register(b0) {
#endif
  uint p_n;
  uint p_pad0;
  uint p_pad1;
  uint p_pad2;
};

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID,
          uint3 gtid : SV_GroupThreadID,
          uint3 gid : SV_GroupID) {
#if PROBE_MODE == 1
  if (dtid.x >= 256u) return;
  g_out.Store(dtid.x * 4, (float)dtid.x + 1000.0f);
#elif PROBE_MODE == 2
  const uint idx = gid.x * 64u + gtid.x;
  if (idx >= 256u) return;
  g_out.Store(idx * 4, (float)idx + 1000.0f);
#elif PROBE_MODE == 3
  if (dtid.x >= 256u) return;
  g_out.Store(dtid.x * 4, (float)p_n);
#elif PROBE_MODE == 4
  // read the input, ignore the UBO
  if (dtid.x >= 256u) return;
  g_out.Store(dtid.x * 4, asfloat(g_in.Load(dtid.x * 4)));
#elif PROBE_MODE == 5
  // UBO bound AND input read, but with a constant bound instead of the UBO value
  if (dtid.x >= 256u) return;
  g_out.Store(dtid.x * 4, asfloat(g_in.Load(dtid.x * 4)) * 2.0f + 1.0f);
#else
  if (dtid.x >= p_n) return;
  g_out.Store(dtid.x * 4, asfloat(g_in.Load(dtid.x * 4)) * 2.0f + 1.0f);
#endif
}
