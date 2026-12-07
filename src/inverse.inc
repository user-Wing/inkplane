  static __m256i roundInverse(__m256i value) {
    const auto bias = _mm256_add_epi32(_mm256_set1_epi32(64), _mm256_srai_epi32(value, 31));
    return _mm256_srai_epi32(_mm256_add_epi32(value, bias), 7);
  }

  static __m256i loadInverseRow(int width, const int* values) {
    if (width == 4)
      return _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(values)));
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values));
  }

  static void storeInverseRow(int width, int* values, __m256i lanes) {
    if (width == 4)
      _mm_storeu_si128(reinterpret_cast<__m128i*>(values), _mm256_castsi256_si128(lanes));
    else
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(values), lanes);
  }

  static bool inverseDct10(int bw, int bh, const int* co, int* out, const int* vertical) {
    int rows[32], columns[32], rowCount = 0, columnCount = 0;
    uint32_t active = 0;
    int nonzero = 0;
    const auto zero = _mm256_setzero_si256();
    // At most 32 terms of magnitude 128 * 16383 in the first pass.
    // After rounding, the second accumulator stays within 32 * 128 * 524256.
    const auto limit = _mm256_set1_epi32(16383);
    for (int v = 0; v < bh; ++v) {
      uint32_t row = 0;
      for (int u = 0; u < bw; u += 8) {
        const auto values = loadInverseRow(bw, co + v * bw + u);
        const auto over = _mm256_cmpgt_epi32(_mm256_abs_epi32(values), limit);
        if (_mm256_movemask_ps(_mm256_castsi256_ps(over))) return false;
        const auto empty = _mm256_cmpeq_epi32(values, zero);
        row |= (uint32_t(~_mm256_movemask_ps(_mm256_castsi256_ps(empty))) & 255u) << u;
      }
      if (row) rows[rowCount++] = v;
      active |= row;
      nonzero += __popcnt(row);
    }
    if (nonzero == 0) {
      fill_n(out, bw * bh, 0);
      return true;
    }
    if (nonzero == 1 && co[0]) {
      const int *unused, *horizontal;
      txMats(bw, 0, &unused, &horizontal);
      const int dc = rnd(I(vertical[0]) * co[0], 128);
      fill_n(out, bw * bh, rnd(I(dc) * horizontal[0], 128));
      return true;
    }
    static const auto transpose = [] {
      std::array<std::array<int, 32 * 32>, 4> result{};
      for (int n : {4, 8, 16, 32}) {
        const int *unused, *matrix;
        txMats(n, 0, &unused, &matrix);
        auto& t = result[sizeCls(n)];
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j)
          t[i * n + j] = matrix[j * n + i];
      }
      return result;
    }();
    const int* horizontal = transpose[sizeCls(bw)].data();
    for (int u = 0; u < bw; ++u) if (active & (1u << u)) columns[columnCount++] = u;
    if (bw >= 16 && residualAvx512()) {
      inverseDctAvx512(bw, bh, co, out, vertical, horizontal, rows, rowCount, columns, columnCount);
      return true;
    }
    for (int j = 0; j < bh; ++j) {
      int temp[32];
      for (int u = 0; u < bw; u += 8) {
        auto sum = zero;
        for (int k = 0; k < rowCount; ++k) {
          const int v = rows[k];
          const auto values = loadInverseRow(bw, co + v * bw + u);
          sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(values, _mm256_set1_epi32(vertical[j * bh + v])));
        }
        storeInverseRow(bw, temp + u, roundInverse(sum));
      }
      for (int i = 0; i < bw; i += 8) {
        auto sum = zero;
        for (int k = 0; k < columnCount; ++k) {
          const int u = columns[k];
          const auto weights = loadInverseRow(bw, horizontal + u * bw + i);
          sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(weights, _mm256_set1_epi32(temp[u])));
        }
        storeInverseRow(bw, out + j * bw + i, roundInverse(sum));
      }
    }
    return true;
  }

  // The largest scored block has 1024 ten-bit pixels, so its SSE fits int.
  static int residualSse10(int bw, int bh, int stride, int maxValue,
                           const int* source, const int* prediction, const int* residual) {
    if (bw >= 16 && residualAvx512())
      return residualSseAvx512(bw, bh, stride, maxValue, source, prediction, residual);
    auto squares = _mm256_setzero_si256();
    const auto zero = _mm256_setzero_si256(), limit = _mm256_set1_epi32(maxValue);
    for (int j = 0; j < bh; ++j) for (int i = 0; i < bw; i += 8) {
      const int k = j * bw + i;
      auto value = _mm256_add_epi32(loadInverseRow(bw, prediction + k), loadInverseRow(bw, residual + k));
      value = _mm256_min_epi32(limit, _mm256_max_epi32(zero, value));
      const auto d = _mm256_sub_epi32(value, loadInverseRow(bw, source + j * stride + i));
      squares = _mm256_add_epi32(squares, _mm256_mullo_epi32(d, d));
    }
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(squares), _mm256_extracti128_si256(squares, 1));
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(sum, sum));
  }
