#include "ipl_input.hpp"
#ifndef JXL_STATIC_DEFINE
#define JXL_STATIC_DEFINE
#endif
#ifndef JXL_THREADS_STATIC_DEFINE
#define JXL_THREADS_STATIC_DEFINE
#endif
#include <jxl/decode_cxx.h>
#include <jxl/thread_parallel_runner_cxx.h>
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {
using Microsoft::WRL::ComPtr;
using Bytes = std::vector<uint8_t>;
using std::runtime_error;

IplImage allocate(UINT w, UINT h, int bits, bool alpha) {
  if (!w || !h || w > 262144 || h > 262144)
    throw runtime_error("Image dimensions out of range");
  return {int(w), int(h), bits, Bytes(size_t(w) * h * 6), Bytes(alpha ? size_t(w) * h * 2 : 0)};
}

IplImage readJxl(const Bytes& bytes) {
  auto runner = JxlThreadParallelRunnerMake(nullptr, JxlThreadParallelRunnerDefaultNumWorkerThreads());
  auto dec = JxlDecoderMake(nullptr);
  auto check = [](JxlDecoderStatus status) {
    if (status != JXL_DEC_SUCCESS) throw runtime_error("Invalid JPEG XL image");
  };
  if (!dec || !runner) throw runtime_error("Cannot create JPEG XL decoder");
  check(JxlDecoderSetParallelRunner(dec.get(), JxlThreadParallelRunner, runner.get()));
  check(JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_BASIC_INFO | JXL_DEC_FULL_IMAGE));
  check(JxlDecoderSetInput(dec.get(), bytes.data(), bytes.size()));
  JxlDecoderCloseInput(dec.get());
  if (JxlDecoderProcessInput(dec.get()) != JXL_DEC_BASIC_INFO) throw runtime_error("Invalid JPEG XL header");
  JxlBasicInfo info{};
  check(JxlDecoderGetBasicInfo(dec.get(), &info));
  if (info.have_animation || info.bits_per_sample > 16 ||
      info.exponent_bits_per_sample || info.alpha_bits > 16 || info.alpha_exponent_bits ||
      info.alpha_premultiplied || info.num_extra_channels != unsigned(info.alpha_bits != 0))
    throw runtime_error("Expected static integer JPEG XL with optional straight alpha");
  if (info.alpha_bits) {
    JxlExtraChannelInfo channel{};
    check(JxlDecoderGetExtraChannelInfo(dec.get(), 0, &channel));
    if (channel.dim_shift) throw runtime_error("Subsampled JPEG XL alpha is unsupported");
  }
  const int bits = info.bits_per_sample == 8 || info.bits_per_sample == 10 ? int(info.bits_per_sample) : 16;
  auto image = allocate(info.xsize, info.ysize, bits, info.alpha_bits != 0);
  if (JxlDecoderProcessInput(dec.get()) != JXL_DEC_NEED_IMAGE_OUT_BUFFER)
    throw runtime_error("Missing JPEG XL frame");
  JxlPixelFormat format{3, JXL_TYPE_UINT16, JXL_LITTLE_ENDIAN, 0};
  check(JxlDecoderSetImageOutBuffer(dec.get(), &format, image.rgb.data(), image.rgb.size()));
  if (bits < 16) {
    const JxlBitDepth depth{JXL_BIT_DEPTH_FROM_CODESTREAM, 0, 0};
    check(JxlDecoderSetImageOutBitDepth(dec.get(), &depth));
  }
  if (!image.alpha.empty())
    check(JxlDecoderSetExtraChannelBuffer(dec.get(), &format, image.alpha.data(), image.alpha.size(), 0));
  if (JxlDecoderProcessInput(dec.get()) != JXL_DEC_FULL_IMAGE || JxlDecoderProcessInput(dec.get()) != JXL_DEC_SUCCESS)
    throw runtime_error("Incomplete or multi-frame JPEG XL");
  // FROM_CODESTREAM applies to the separate alpha buffer at its own bit depth.
  if (bits < 16 && info.alpha_bits && info.alpha_bits < 16) {
    const unsigned limit = (1u << info.alpha_bits) - 1;
    auto* a = reinterpret_cast<uint16_t*>(image.alpha.data());
    for (size_t i = 0; i < image.alpha.size() / 2; ++i)
      a[i] = uint16_t((a[i] * 65535u + limit / 2) / limit);
  }
  return image;
}

// WIC exposes APNG as a still and may erase the transparent gray in an indexed tRNS palette.
bool pngAlpha(const Bytes& file, int& gray) {
  if (file.size() < 33) throw runtime_error("Invalid PNG header");
  const int depth = file[24], type = file[25];
  bool alpha = type == 4 || type == 6;
  for (size_t i = 33; i + 12 <= file.size();) {
    const auto* p = &file[i];
    size_t n = size_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3];
    if (i + n + 12 > file.size()) break;
    if (!memcmp(p + 4, "acTL", 4)) throw runtime_error("Animated PNG is unsupported");
    if (!memcmp(p + 4, "tRNS", 4)) {
      alpha = true;
      if (type == 0 && n == 2 && depth >= 1 && depth <= 8) gray = p[9] * 255 / ((1 << depth) - 1);
    }
    if (!memcmp(p + 4, "IEND", 4)) return alpha;
    i += n + 12;
  }
  throw runtime_error("Incomplete PNG");
}

void checkWic(HRESULT hr) {
  if (FAILED(hr)) throw runtime_error("WIC could not decode the image without conversion loss");
}

IplImage readWic(Bytes& bytes) {
  ComPtr<IWICImagingFactory> factory;
  ComPtr<IWICStream> stream;
  ComPtr<IWICBitmapDecoder> decoder;
  checkWic(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)));
  checkWic(factory->CreateStream(&stream));
  if (bytes.size() > UINT32_MAX) throw runtime_error("Input too large for WIC memory stream");
  checkWic(stream->InitializeFromMemory(bytes.data(), UINT(bytes.size())));
  checkWic(factory->CreateDecoderFromStream(stream.Get(), &GUID_VendorMicrosoft, WICDecodeMetadataCacheOnDemand, &decoder));
  GUID container, fmt;
  UINT count, w, h;
  checkWic(decoder->GetContainerFormat(&container));
  const bool png = container == GUID_ContainerFormatPng, bmp = container == GUID_ContainerFormatBmp;
  const bool webp = container == GUID_ContainerFormatWebp;
  if (!png && !bmp && !webp && container != GUID_ContainerFormatTiff)
    throw runtime_error("Expected PNG, JXL, BMP, TIFF or lossless WebP");
  if (webp && (bytes.size() < 25 || memcmp(&bytes[12], "VP8L", 4) || bytes[20] != 0x2f))
    throw runtime_error("Expected simple lossless WebP (VP8L)");
  checkWic(decoder->GetFrameCount(&count));
  if (count != 1) throw runtime_error("Expected a single image");
  ComPtr<IWICBitmapFrameDecode> frame;
  checkWic(decoder->GetFrame(0, &frame));
  checkWic(frame->GetSize(&w, &h));
  checkWic(frame->GetPixelFormat(&fmt));

  const bool rgb16 = fmt == GUID_WICPixelFormat48bppRGB, rgba16 = fmt == GUID_WICPixelFormat64bppRGBA;
  const bool gray16 = fmt == GUID_WICPixelFormat16bppGray, bgra = fmt == GUID_WICPixelFormat32bppBGRA;
  const bool indexed = fmt == GUID_WICPixelFormat1bppIndexed || fmt == GUID_WICPixelFormat2bppIndexed ||
                       fmt == GUID_WICPixelFormat4bppIndexed || fmt == GUID_WICPixelFormat8bppIndexed;
  const bool bgrx = bmp && fmt == GUID_WICPixelFormat32bppBGR;
  int key = -1;
  const bool alpha = png ? pngAlpha(bytes, key) : webp || rgba16 || bgra;
  if (webp && !bgra && fmt != GUID_WICPixelFormat32bppRGBA) throw runtime_error("WebP alpha unavailable");
  if (indexed && !png && !bmp) throw runtime_error("Indexed TIFF may lose palette precision");
  if (png && ((bytes[24] == 16) != (rgb16 || rgba16 || gray16) ||
              (!indexed && alpha != (bgra || rgba16))))
    throw runtime_error("PNG precision or alpha unavailable");
  ComPtr<IWICBitmapSource> source = frame;
  if (!rgb16 && !rgba16 && !gray16 && !bgra && !bgrx) {
    if (!indexed && !webp && fmt != GUID_WICPixelFormat24bppBGR && fmt != GUID_WICPixelFormat8bppGray &&
        fmt != GUID_WICPixelFormatBlackWhite && fmt != GUID_WICPixelFormat2bppGray && fmt != GUID_WICPixelFormat4bppGray)
      throw runtime_error("Unsupported or premultiplied pixel format");
    checkWic(WICConvertBitmapSource(GUID_WICPixelFormat32bppBGRA, frame.Get(), source.ReleaseAndGetAddressOf()));
  }
  auto image = allocate(w, h, rgb16 || rgba16 || gray16 ? 16 : 8, alpha);
  if (rgb16) {
    for (UINT y = 0; y < h; y += 32) {
      WICRect rect{0, int(y), int(w), int(h - y < 32 ? h - y : 32)};
      checkWic(frame->CopyPixels(&rect, w * 6, w * 6 * rect.Height, image.rgb.data() + size_t(y) * w * 6));
    }
    return image;
  }
  const UINT stride = w * (gray16 ? 2 : rgba16 ? 8 : 4);
  Bytes rows(stride * 32);
  auto rgb = image.rgb.data();
  auto a = image.alpha.data();
  int filler = -1;
  bool unusedAlpha = webp && !(bytes[24] & 16);  // The VP8L alpha flag is only a hint.
  for (UINT y = 0; y < h; y += 32) {
    WICRect rect{0, int(y), int(w), int(h - y < 32 ? h - y : 32)};
    checkWic(source->CopyPixels(&rect, stride, stride * rect.Height, rows.data()));
    for (UINT i = 0; i < w * rect.Height; ++i, rgb += 6) {
      if (gray16) {
        for (int c = 0; c < 3; ++c) memcpy(rgb + 2 * c, &rows[2 * i], 2);
      } else if (rgba16) {
        memcpy(rgb, &rows[8 * i], 6);
        memcpy(a, &rows[8 * i + 6], 2);
        a += 2;
      } else {
        const auto* p = &rows[4 * i];
        if (bgrx) {
          if (filler == -1) filler = p[3];
          if ((filler != 0 && filler != 255) || p[3] != filler) throw runtime_error("Ambiguous 32-bit BMP alpha");
        }
        for (int c = 0; c < 3; ++c) rgb[2 * c] = key >= 0 && !p[3] ? uint8_t(key) : p[2 - c];
        if (alpha) {
          a[0] = a[1] = p[3];
          a += 2;
        }
        if (p[3] != 255) unusedAlpha = false;
      }
    }
  }
  if (unusedAlpha) image.alpha.clear();
  return image;
}
}  // namespace

IplImage readImage(const wchar_t* path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  const auto size = f.tellg();
  if (size <= 0) throw runtime_error("Cannot open image or invalid input size");
  Bytes bytes(static_cast<size_t>(size));
  if (!f.seekg(0).read(reinterpret_cast<char*>(bytes.data()), bytes.size())) throw runtime_error("Cannot read image");
  const auto sig = JxlSignatureCheck(bytes.data(), bytes.size());
  if (sig == JXL_SIG_CODESTREAM || sig == JXL_SIG_CONTAINER) return readJxl(bytes);
#ifdef IPL_JPEG
  if (bytes.size() >= 2 && bytes[0] == 255 && bytes[1] == 216) return readJpeg(std::move(bytes));
#endif
  return readWic(bytes);
}
