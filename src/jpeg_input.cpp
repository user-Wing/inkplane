#include "ipl_input.hpp"
#include <cstdio>
#include <utility>
#include <stdexcept>
#include <jpeglib.h>

// Keep libjpeg's reference pixels and quantized blocks from the same scan.
IplImage readJpeg(std::vector<uint8_t> bytes) {
  struct Decoder {
    jpeg_decompress_struct d{};
    jpeg_error_mgr err{};
    ~Decoder() { jpeg_destroy_decompress(&d); }
  };
  auto owner = std::make_shared<Decoder>();
  auto& decoder = *owner;
  auto& d = decoder.d;
  d.err = jpeg_std_error(&decoder.err);
  d.err->error_exit = [](j_common_ptr c) {
    char text[JMSG_LENGTH_MAX];
    c->err->format_message(c, text);
    throw std::runtime_error(text);
  };
  jpeg_create_decompress(&d);
  if (bytes.size() > UINT32_MAX) throw std::runtime_error("Input too large for JPEG memory stream");
  jpeg_mem_src(&d, bytes.data(), static_cast<unsigned long>(bytes.size()));
  jpeg_read_header(&d, TRUE);
  if (d.data_precision != 8 || (d.jpeg_color_space != JCS_YCbCr && d.jpeg_color_space != JCS_GRAYSCALE &&
                                d.jpeg_color_space != JCS_RGB))
    throw std::runtime_error("Expected 8-bit YCbCr, RGB or gray JPEG");
  d.out_color_space = JCS_RGB;
  d.dct_method = JDCT_ISLOW;
  d.do_fancy_upsampling = TRUE;
  d.buffered_image = TRUE;
  jpeg_start_decompress(&d);
  while (!jpeg_input_complete(&d)) jpeg_consume_input(&d);
  int w = d.output_width, h = d.output_height;
  IplImage image{w, h, 8};
  const auto* c = d.comp_info;
  bool supported = d.jpeg_color_space == JCS_YCbCr && c[0].h_samp_factor <= 2 &&
      c[0].v_samp_factor <= 2 && c[1].h_samp_factor == 1 && c[1].v_samp_factor == 1 &&
      c[2].h_samp_factor == 1 && c[2].v_samp_factor == 1;
  if (supported) for (int i = 0; i < 3; ++i) {
    if (!c[i].quant_table) throw std::runtime_error("Missing JPEG quantization table");
    for (auto q : c[i].quant_table->quantval) if (q > 255) supported = false;
  }
  image.rgb.resize(size_t(w) * h * (supported ? 3 : 6));
  // After the final scan libjpeg-turbo only reads its resident coefficient rows.
  // Overlap reference RGB conversion with entropy coding, then join before correction.
  auto render = [owner, bytes = std::move(bytes), dst = image.rgb.data(), w] {
    auto& d = owner->d;
    jpeg_start_output(&d, d.input_scan_number);
    while (d.output_scanline < d.output_height) {
      JSAMPROW row = dst + size_t(d.output_scanline) * w * 3;
      jpeg_read_scanlines(&d, &row, 1);
    }
    jpeg_finish_output(&d);
    if (owner->err.num_warnings) throw std::runtime_error("Damaged JPEG input");
  };
  if (supported) {
    auto arrays = jpeg_read_coefficients(&d);
    image.jpegOwner = owner;
    image.sx = c[0].h_samp_factor;
    image.sy = c[0].v_samp_factor;
    for (int i = 0; i < 3; ++i) {
      auto& plane = image.jpeg[i];
      plane.rows.resize(c[i].height_in_blocks);
      for (int k = 0; k < 64; ++k) plane.quant[k] = c[i].quant_table->quantval[k];
      for (unsigned y = 0; y < c[i].height_in_blocks; ++y) {
        auto row = d.mem->access_virt_barray((j_common_ptr)&d, arrays[i], y, 1, FALSE);
        plane.rows[y] = row[0][0];
      }
    }
    image.jpegReady = std::async(std::launch::async, std::move(render)).share();
  } else {
    render();
    for (size_t i = size_t(w) * h * 3; i--;) {
      image.rgb[2 * i] = image.rgb[i];
      image.rgb[2 * i + 1] = 0;
    }
  }
  return image;
}
