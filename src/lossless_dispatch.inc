// Shared ILB1 command order for D3D12 and Vulkan. Each submit waits for
// readback, so the host may reuse upload memory after it returns.
  memcpy(mapped, src, N * 24);
  begin();
  dispatch(cache.lift, upload, upload, planes, (N + 255) / 256);
  transition(planes, uav, srv);
  dispatch(cache.classify, planes, planes, result, (N + 255) / 256);
  submit(result, 4 * N);

  std::vector<uint32_t> ids[64];
  for (auto& group : ids) group.reserve(N / 32);
  auto* cls = static_cast<const uint32_t*>(read);
  for (uint32_t i = 0; i < N; i++) {
    uint32_t id = cls[i];
    if (id == 0xffffffff) continue;
    if (id & ~0x1f1fu) throw std::runtime_error("invalid GPU class index");
    ids[id & 31].push_back(i);
    ids[32 + ((id >> 8) & 31)].push_back(i);
  }
  auto* index = static_cast<uint32_t*>(mapped);
  for (uint32_t id = 0; id < 64; id++) {
    const auto& v = ids[id];
    auto* dst = index + id * cap;
    if (v.size() <= cap) {
      if (!v.empty()) memcpy(dst, v.data(), v.size() * 4);
      memset(dst + v.size(), 0, (cap - v.size()) * 4);
    } else {
      for (size_t i = 0; i < cap; i++) dst[i] = v[i * v.size() / cap];
    }
  }

  begin();
  for (uint32_t b = 0; b < 4; b++) {
    constants[2] = b;
    constants[6] = taps[b] + 3;
    constants[7] = pitch[b];
    dispatch(cache.gather, planes, upload, samples[b], 32 * cap / 128);
    transition(samples[b], uav, srv);
  }
  // Separate upload ranges keep the sample indices alive through the first dispatch.
  std::vector<int> coef(modelBytes / 4);
  auto sendModels = [&](bool trained) {
    auto* data = static_cast<float*>(mapped) + 64 * cap;
    for (uint32_t id = 0; id < 128; id++)
      for (uint32_t j = 0; j < 192; j++)
        for (uint32_t c = 0; c < 3; c++) {
          uint32_t k = (id * 192 + j) * 3 + c;
          data[k] = j == taps[id / 32] + c ? 1.f : trained ? -coef[k] / 2048.f : 0.f;
        }
    copyModels(64 * cap * 4);
    transition(models, copied, srv);
  };
  for (uint32_t it = 0; it < iterations; it++) {
    if (it) begin();
    sendModels(it != 0);
    constants[4] = it;
    for (uint32_t b = 0; b < 4; b++) {
      uint32_t d = pitch[b];
      constants[2] = b;
      constants[6] = taps[b] + 3;
      constants[7] = d;
      if (b) transition(weights, srv, uav);
      dispatch(cache.reweight, samples[b], models, weights, 32 * cap / 128);
      transition(weights, uav, srv);
      if (b) transition(partial, srv, uav);
      dispatch(cache.gram, samples[b], weights, partial, d / 64, d / 64, 32 * chunks);
      transition(partial, uav, srv);
      dispatch(cache.reduce, partial, partial, moments, 32 * d * d / 1024, 1, 1, b * matrix);
    }
    submit(moments, matrix * 4);

    solve(static_cast<const float*>(read), coef.data(), packedGram);
  }
  // A zero grid requests the fitted models only. Leave unmapping to the backend.
  if (nx && ny) {
    constants[4] = uint32_t(bits);
    constants[6] = nx;
    constants[7] = ny;
    memcpy(mapped, coef.data(), modelBytes);
    begin();
    copyModels(0);
    transition(models, copied, srv);
    for (uint32_t b = 0; b < 4; b++) {
      constants[2] = b;
      dispatch(cache.emit, planes, models, result, (N + 127) / 128);
    }
    transition(result, uav, srv);
    transition(planes, srv, uav);
    dispatch(cache.avg, result, result, planes, 12 * nx * ny);
    transition(planes, uav, srv);
    // The two largest feature buffers are free after fitting.
    auto& act = samples[2];
    auto& symbols = samples[3];
    dispatch(cache.activity, result, planes, act, (3 * N + 255) / 256);
    transition(act, uav, srv);
    dispatch(cache.tokens, result, act, symbols, (3 * N + 127) / 128);
    submit(symbols, N * 48);

    const auto* firstSymbol = static_cast<const uint32_t*>(read);
    outSymbols.assign(firstSymbol, firstSymbol + N * 12);
  }
