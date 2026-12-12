#pragma once

// Patched header for the bounds-checked rANS decoder.
// MIT-licensed derived work of the upstream file (c) 2025 lyq133.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "rans64.h"

#include <cstddef>
#include <string>
#include <vector>

namespace py = pybind11;

struct RansSymbol {
  uint16_t start;
  uint16_t range;
  bool bypass; // bypass flag to write raw bits to the stream
};

/* NOTE: Warning, we buffer everything for now... In case of large files we
 * should split the bitstream into chunks... Or for a memory-bounded encoder
 **/
class ubransEncoder {
public:
  ubransEncoder() = default;

  ubransEncoder(const ubransEncoder &) = delete;
  ubransEncoder(ubransEncoder &&) = delete;
  ubransEncoder &operator=(const ubransEncoder &) = delete;
  ubransEncoder &operator=(ubransEncoder &&) = delete;

  void encode_with_indexes(const py::array_t<int32_t> &symbols,
                           const py::array_t<int32_t> &indexes,
                           const py::array_t<int32_t> &cdfs,
                           const py::array_t<int32_t> &cdfs_sizes,
                           const py::array_t<int32_t> &offsets);

  py::bytes flush();

private:
  std::vector<RansSymbol> _syms;
};

class ubransDecoder {
public:
  ubransDecoder() = default;

  ubransDecoder(const ubransDecoder &) = delete;
  ubransDecoder(ubransDecoder &&) = delete;
  ubransDecoder &operator=(const ubransDecoder &) = delete;
  ubransDecoder &operator=(ubransDecoder &&) = delete;

  void set_stream(const std::string &encoded);

  py::array_t<int32_t>
  decode_stream(const py::array_t<int32_t> &indexes,
                const py::array_t<int32_t> &cdfs,
                const py::array_t<int32_t> &cdfs_sizes,
                const py::array_t<int32_t> &offsets);

    // Number of bytes of the declared stream the decoder actually consumed.
  size_t bytes_used() const;
  // True when the decoder read past the declared stream length (a desync).
  bool overran() const;
  // The declared length of the stream set by set_stream().
  size_t declared_bytes() const;
  // True when a desync was detected. Set in both modes; in non-strict mode the decoder
  // keeps going (the buffer is bounds-checked, so the output is safe to read) instead of
  // throwing, so a file never fails to decode outright.
  bool desync_detected() const;

  // Strict mode (default false): when true, a desync raises a RuntimeError so a caller
  // can verify exactness in tests. When false, the decoder records the desync and
  // continues, returning the best-effort output with the flag set.
  void set_strict(bool v);
  bool strict() const;

private:
  // Throws when the range-coder pointer has left the buffer. In non-strict mode the
  // caller gets a flag instead of an exception.
  void _check_ptr(const char *where);
  // Handle a desync: throw in strict mode, otherwise record it and keep going.
  void _desync(const char *where);

  Rans64State _rans;
  // Own buffer with a poisoned sentinel tail, so an over-read stays inside our
  // allocation instead of running off the end of the heap.
  std::vector<uint8_t> _buffer;
  uint32_t *_ptr = nullptr;
  uint32_t *_ptr_start = nullptr;
  size_t _declared_bytes = 0;
  size_t _bytes_used = 0;
  bool _overran = false;
  bool _desync_detected = false;
  bool _strict = false;
};
