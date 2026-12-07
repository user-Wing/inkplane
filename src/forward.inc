    if (d == 10 && type == 0) {
      int intermediate[32*32], sums[32*32];
      if (bw==4 && bh==4) {
        forward4x4(res,sums);
      } else if (bw>=8) {
        for (int j=0; j<bh; ++j) for (int u=0; u<bw; ++u)
          intermediate[j*bw+u] = dotDct10(horizontal+u*bw,res+j*bw,bw);
        verticalDct8(vertical,intermediate,bw,bh,sums);
      } else {
        for (int j=0; j<bh; ++j) for (int u=0; u<bw; ++u)
          intermediate[u*bh+j] = dotDct10(horizontal+u*bw,res+j*bw,bw);
        for (int v=0; v<bh; ++v) for (int u=0; u<bw; ++u)
          sums[v*bw+u] = dotDct10(vertical+v*bh,intermediate+u*bh,bh);
      }
      if (unrounded) std::copy_n(sums, bw*bh, unrounded);
      quantizeDct10(sums, qs, co, bw*bh, residualAvx512());
      return;
    }
