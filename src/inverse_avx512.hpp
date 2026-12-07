#pragma once

void inverseDctAvx512(int bw, int bh, const int* co, int* out,
                     const int* vertical, const int* horizontal,
                     const int* rows, int rowCount, const int* columns, int columnCount);

int residualSseAvx512(int bw, int bh, int stride, int maxValue,
                      const int* source, const int* prediction, const int* residual);
