// ILB2 RGB16 context model. Shared by the CPU and compute shaders.
// Each band has separate G, R-G and B-G weights. Input log amplitudes
// are in eighths of a bit, and the regression coefficients are Q5.
static const int ilbContext[12][7] = {
    {27, 0, 2, 5, 0, 0, 0},  {20, 0, 2, 4, 6, 0, 1}, {18, 0, 1, 3, 4, 4, 2},
    {17, 10, 4, 4, 0, 0, 0}, {14, 4, 3, 2, 6, 0, 7}, {15, 6, 2, 2, 4, 6, 4},
    {17, 11, 4, 4, 0, 0, 0}, {14, 11, 3, 1, 6, 0, 3}, {10, 11, 2, 1, 5, 7, 4},
    {11, 19, 4, 3, 0, 0, 0}, {7, 16, 2, 1, 6, 0, 8}, {10, 15, 1, 1, 3, 5, 4}};

int ilbLevel(int k, int avg, int guide, int correction, int grad, int green, int red, int greenAvg) {
  int score = ilbContext[k][0] * avg + ilbContext[k][1] * guide + ilbContext[k][2] * correction +
              ilbContext[k][3] * grad + ilbContext[k][4] * green + ilbContext[k][5] * red +
              ilbContext[k][6] * greenAvg;
  return clamp((score >> 7) - (k >= 5 && k % 3u != 0 ? 7 : 6), 0, 15);
}
