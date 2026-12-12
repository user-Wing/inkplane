#pragma once
#include <stdint.h>
#ifndef INK_API
#define INK_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
// Results remain valid until the next call on this thread. Negative return
// values carry an error message in log. RGB input is tightly packed RGBA/RGBX.
typedef struct InkResult {
    const uint8_t *data;
    int size;
    const char *log;
} InkResult;
typedef struct InkLayout {
    int w, h;
    char format[32];
    uint8_t range, primaries, transfer, space, chroma;
} InkLayout;
INK_API int ink_warm(InkResult *out);
INK_API void ink_release(void);
INK_API int ink_rgb(const uint8_t *pixels, int sw, int sh, int cw, int ch, int w, int h,
            int alpha, const uint32_t *correction, int q, int speed, InkResult *out);
INK_API int ink_yuv(const uint8_t *pixels, int w, int h, int q, int speed, InkResult *out);
/* A named preset takes either a raw q (crf=-1) or a CRF. */
INK_API int ink_rgb_preset(const uint8_t *pixels, int sw, int sh, int cw, int ch, int w, int h,
            int alpha, const uint32_t *correction, int q, int preset, int crf, InkResult *out);
INK_API int ink_yuv_preset(const uint8_t *pixels, int w, int h, int q, int preset, int crf, InkResult *out);
INK_API int ink_lossless(const uint8_t *pixels, int size, const InkLayout *layout, const uint8_t *icc,
            int icc_size, int preset, InkResult *out);
/* Attach straight A16LE to a finished color packet. Use alpha=0 on ink_rgb
   to avoid compositing the RGB input over white before attaching the plane. */
INK_API int ink_alpha_pack(const uint8_t *packet, int size, int w, int h,
            const uint8_t *alpha, int alpha_size, InkResult *out);
/* On success out contains the original color packet. Both buffers have the
   same lifetime as ink_decode output. */
INK_API int ink_alpha_split(const uint8_t *packet, int size, const uint8_t **alpha,
            int *alpha_size, InkResult *out);
INK_API int ink_decode(const uint8_t *packet, int size, InkLayout *layout, const uint8_t **icc,
            int *icc_size, InkResult *out);
#ifdef __cplusplus
}
#endif
