// Keep both backends on the same scratch layout and sample budget.
  const uint32_t w = width / 2, h = height / 2, N = w * h;
  constexpr uint32_t chunks = 8, iterations = 6;
  const uint32_t cap = std::min(sampleLimit, (N + 127) / 128 * 128);
  constexpr uint32_t matrix = classes * capacity * capacity * 4, modelBytes = 128 * capacity * 12;
  auto& [upload, staging, planes, result, partial, models, moments, weights, samples] = cache.buffers;
  buffer(upload, std::max(N * 24, modelBytes + 64 * cap * 4), uploadHeap);
  buffer(staging, std::max(N * 48, matrix * 4), readHeap);
  buffer(planes, N * 48);
  buffer(result, N * 48);
  buffer(partial, matrix * chunks);
  buffer(models, modelBytes);
  buffer(moments, 4 * matrix);
  buffer(weights, 32 * cap * 4);
  for (int b = 0; b < 4; b++) buffer(samples[b], std::max(b >= 2 ? N * 48 : 0u, 32 * cap * pitch[b] * 2));
  uint32_t constants[] = {w, h, 0, cap, uint32_t(bits), chunks, 0, 0};
