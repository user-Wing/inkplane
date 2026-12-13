// Read a full-resolution JPEG XL first frame without FFmpeg's AVFrame size limit.
#define JXL_STATIC_DEFINE
#define JXL_THREADS_STATIC_DEFINE
#define NOMINMAX
#include <jxl/decode_cxx.h>
#include <jxl/thread_parallel_runner_cxx.h>
#include <windows.h>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
using std::runtime_error;

struct Mapping {
  HANDLE file = INVALID_HANDLE_VALUE;
  HANDLE map = nullptr;
  void* data = nullptr;
  ~Mapping() {
    if (data) UnmapViewOfFile(data);
    if (map) CloseHandle(map);
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
  }

  void open(const wchar_t* path, uint64_t bytes = 0) {
    file = CreateFileW(path, bytes ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ, FILE_SHARE_READ,
                       nullptr, bytes ? CREATE_NEW : OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file != INVALID_HANDLE_VALUE)
      map = CreateFileMappingW(file, nullptr, bytes ? PAGE_READWRITE : PAGE_READONLY,
                               DWORD(bytes >> 32), DWORD(bytes), nullptr);
    if (map) data = MapViewOfFile(map, bytes ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, 0);
    if (!data) throw std::system_error(GetLastError(), std::system_category(), "Cannot map JPEG XL input or raster");
  }
};

void check(JxlDecoderStatus status) {
  if (status != JXL_DEC_SUCCESS) throw runtime_error("JPEG XL decoder setup failed");
}
}  // namespace

int wmain(int argc, wchar_t** argv) try {
  if (argc != 3) throw runtime_error("Usage: ipl-jxl.exe INPUT.jxl OUTPUT.rgba64");
  Mapping input, output;
  input.open(argv[1]);
  auto runner = JxlThreadParallelRunnerMake(nullptr, JxlThreadParallelRunnerDefaultNumWorkerThreads());
  auto decoder = JxlDecoderMake(nullptr);
  auto* dec = decoder.get();
  if (!dec || !runner) throw runtime_error("Cannot create JPEG XL decoder");
  check(JxlDecoderSetParallelRunner(dec, JxlThreadParallelRunner, runner.get()));
  check(JxlDecoderSetKeepOrientation(dec, JXL_TRUE));
  check(JxlDecoderSetUnpremultiplyAlpha(dec, JXL_TRUE));
  check(JxlDecoderSubscribeEvents(dec, JXL_DEC_BASIC_INFO | JXL_DEC_FULL_IMAGE));
  check(JxlDecoderSetInput(dec, static_cast<const uint8_t*>(input.data), std::filesystem::file_size(argv[1])));
  JxlDecoderCloseInput(dec);
  if (JxlDecoderProcessInput(dec) != JXL_DEC_BASIC_INFO) throw runtime_error("Invalid JPEG XL header");
  JxlBasicInfo info{};
  check(JxlDecoderGetBasicInfo(dec, &info));
  if (!info.xsize || !info.ysize || info.xsize > 262144 || info.ysize > 262144)
    throw runtime_error("JPEG XL dimensions outside IPL range 1..262144");
  if (JxlDecoderProcessInput(dec) != JXL_DEC_NEED_IMAGE_OUT_BUFFER)
    throw runtime_error("Missing JPEG XL frame");
  const JxlPixelFormat format{4, JXL_TYPE_UINT16, JXL_LITTLE_ENDIAN, 0};
  size_t bytes = 0;
  check(JxlDecoderImageOutBufferSize(dec, &format, &bytes));
  if (bytes != uint64_t(info.xsize) * info.ysize * 8) throw runtime_error("Invalid JPEG XL raster size");
  if (std::filesystem::space(std::filesystem::absolute(argv[2]).parent_path()).available < bytes)
    throw runtime_error("Insufficient disk space for JPEG XL raster");
  output.open(argv[2], bytes);
  check(JxlDecoderSetImageOutBuffer(dec, &format, output.data, bytes));
  if (JxlDecoderProcessInput(dec) != JXL_DEC_FULL_IMAGE) throw runtime_error("Incomplete JPEG XL frame");
  std::cout << info.xsize << ' ' << info.ysize << ' ' << info.bits_per_sample << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
