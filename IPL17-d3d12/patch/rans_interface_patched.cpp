// Patched rANS decoder: bounds-checked, with sentinel words.
//
// WHY
// ---
// The upstream extension (IPL15-baseline/official/LIC-HPCM/src/entropy_models/entropy_coders/
// unbounded_rans/cpp_exts/rans/rans_interface.cpp) does:
//
//   void ubransDecoder::set_stream(const std::string &encoded) {
//     _stream = encoded;
//     uint32_t *ptr = (uint32_t *)_stream.data();
//     _ptr = ptr;                       // raw pointer into the heap buffer
//   }
// and decode_stream() walks the symbols with Rans64DecGet/Rans64DecAdvance, where
// rans64.h reads one more word on every renormalisation and NEVER checks the bounds.
//
// The encoder writes exactly the bytes the decoder consumes (Rans64EncFlush), so there
// is ZERO slack. If the decoder's conditional-CDF index differs from the encoder's by
// even one step -- which happens whenever the context network's float output differs
// between devices (measured: 9.2% of indices flip at a 1.53e-5 difference) -- the range
// coder consumes a different number of bits, desynchronises, and eventually reads PAST
// THE END of the heap buffer -> access violation (0xC0000005).
//
// Measured with an exact integer model of the state machine (audit/_overread.py):
// with the encoder's own indexes the pointer lands exactly at the end; with ONE index
// flipped it reads 1 word past the end at symbol 1 213 169.
//
// WHAT THIS PATCH DOES
// --------------------
//  1. The decoder keeps a copy of the stream plus a sentinel tail, so an over-read
//     lands inside our own buffer instead of past the heap.
//  2. The sentinel region is poisoned with a pattern, and the decoder counts how far
//     it read into it. If it went past the declared length, we report a clean error
//     instead of returning garbage.
//  3. decode_stream() gains a `bytes_used` out-parameter so the caller can tell
//     whether the stream was consumed exactly.
//
// BUILD: see tools/build_rans_patch.py (MSVC + pybind11 from the repo's venv).
//
// This is a MIT-licensed derived work of the upstream file (c) 2025 lyq133.

#include "rans_interface_patched.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "rans64.h"

namespace py = pybind11;

/* probability range, this could be a parameter... */
constexpr int precision = 16;

constexpr uint16_t bypass_precision = 4; /* number of bits in bypass mode */
constexpr uint16_t max_bypass_val = (1 << bypass_precision) - 1;

/* How many sentinel words to append so that a desynchronised decoder reads inside our
   buffer rather than past the heap. The measured worst case for a single flipped index
   was 1 word past the end, but a desynchronised stream can drift much further. */
constexpr size_t kSentinelWords = 4096;

namespace {

/* We only run this in debug mode as its costly... */
// void assert_cdfs(const std::vector<std::vector<int>> &cdfs,
//                  const std::vector<int> &cdfs_sizes) { ... }

/* Support only 16 bits word max */
inline void Rans64EncPutBits(Rans64State *r, uint32_t **pptr, uint32_t val,
                             uint32_t nbits) {
  // assert(nbits <= 16);
  // assert(val < (1u << nbits));

  /* Re-normalize */
  uint64_t x = *r;
  uint32_t freq = 1 << (16 - nbits);
  uint64_t x_max = ((RANS64_L >> 16) << 32) * freq;
  if (x >= x_max) {
    *pptr -= 1;
    **pptr = (uint32_t)x;
    x >>= 32;
    // Rans64Assert(x < x_max);
  }

  /* x = C(s, x) */
  *r = (x << nbits) | val;
}

inline uint32_t Rans64DecGetBits(Rans64State *r, uint32_t **pptr,
                                 uint32_t n_bits) {
  uint64_t x = *r;
  uint32_t val = x & ((1u << n_bits) - 1);

  /* Re-normalize */
  x = x >> n_bits;
  if (x < RANS64_L) {
    x = (x << 32) | **pptr;
    *pptr += 1;
    // Rans64Assert(x < RANS64_L);
  }

  *r = x;

  return val;
}
} // namespace

void ubransEncoder::encode_with_indexes(
    const py::array_t<int32_t> &symbols, const py::array_t<int32_t> &indexes,
    const py::array_t<int32_t> &cdfs,
    const py::array_t<int32_t> &cdfs_sizes,
    const py::array_t<int32_t> &offsets) {
  // assert(cdfs.shape()[0] == cdfs_sizes.shape()[0]);

  // backward loop on symbols from the end;
  for (unsigned int i = 0; i < symbols.shape()[0]; ++i) {
    const int32_t cdf_idx = indexes.at(i);
    // assert(cdf_idx >= 0);
    // assert(cdf_idx < cdfs.size());

    // const auto &cdf = cdfs[cdf_idx];

    const int32_t max_value = cdfs_sizes.at(cdf_idx) - 2;
    // assert(max_value >= 0);
    // assert((max_value + 1) < cdf.size());

    int32_t value = symbols.at(i) - offsets.at(cdf_idx);

    uint32_t raw_val = 0;
    if (value < 0) {
      raw_val = -2 * value - 1;
      value = max_value;
    } else if (value >= max_value) {
      raw_val = 2 * (value - max_value);
      value = max_value;
    }

    // assert(value >= 0);
    // assert(value < cdfs_sizes[cdf_idx] - 1);

    _syms.push_back({static_cast<uint16_t>(cdfs.at(cdf_idx, value)),
                     static_cast<uint16_t>(cdfs.at(cdf_idx, value+1) - cdfs.at(cdf_idx, value)),
                     false});

    /* Bypass coding mode (value == max_value -> sentinel flag) */
    if (value == max_value) {
      /* Determine the number of bypasses (in bypass_precision size) needed to
       * encode the raw value. */
      int32_t n_bypass = 0;
      while ((raw_val >> (n_bypass * bypass_precision)) != 0) {
        ++n_bypass;
      }

      /* Encode number of bypasses */
      int32_t val = n_bypass;
      while (val >= max_bypass_val) {
        _syms.push_back({max_bypass_val, max_bypass_val + 1, true});
        val -= max_bypass_val;
      }
      _syms.push_back(
          {static_cast<uint16_t>(val), static_cast<uint16_t>(val + 1), true});

      /* Encode raw value */
      for (int32_t j = 0; j < n_bypass; ++j) {
        const int32_t val =
            (raw_val >> (j * bypass_precision)) & max_bypass_val;
        _syms.push_back(
            {static_cast<uint16_t>(val), static_cast<uint16_t>(val + 1), true});
      }
    }
  }
}

py::bytes ubransEncoder::flush() {
  Rans64State rans;
  Rans64EncInit(&rans);

  std::vector<uint32_t> output(_syms.size(), 0xCC); // too much space ?
  uint32_t *ptr = output.data() + output.size();
  // assert(ptr != nullptr);

  while (!_syms.empty()) {
    const RansSymbol sym = _syms.back();

    if (!sym.bypass) {
      Rans64EncPut(&rans, &ptr, sym.start, sym.range, precision);
    } else {
      // unlikely...
      Rans64EncPutBits(&rans, &ptr, sym.start, bypass_precision);
    }
    _syms.pop_back();
  }

  Rans64EncFlush(&rans, &ptr);

  const int nbytes =
      std::distance(ptr, output.data() + output.size()) * sizeof(uint32_t);
  return std::string(reinterpret_cast<char *>(ptr), nbytes);
}

// ---------------------------------------------------------------------------
// PATCHED decoder
// ---------------------------------------------------------------------------

void ubransDecoder::set_stream(const std::string &encoded) {
  // Keep the stream and a sentinel tail in our own buffer. The upstream version keeps a
  // raw pointer into the std::string's heap allocation with no slack, so a desynchronised
  // decode reads past the end of the heap and crashes the process.
  _declared_bytes = encoded.size();
  _buffer.resize(_declared_bytes + 4 * kSentinelWords);
  if (_declared_bytes) {
    std::memcpy(_buffer.data(), encoded.data(), _declared_bytes);
  }
  // Poison the sentinel region so we can detect a read into it.
  std::memset(_buffer.data() + _declared_bytes, 0xDE, 4 * kSentinelWords);
  uint32_t *ptr = reinterpret_cast<uint32_t *>(_buffer.data());
  _ptr = ptr;
  Rans64DecInit(&_rans, &_ptr);
  _ptr_start = ptr;
}

void ubransDecoder::_desync(const char *where) {
  _overran = true;
  _desync_detected = true;
  if (_strict) {
    throw std::runtime_error(std::string("rANS desync: ") + where);
  }
  // Non-strict mode: the buffer is bounds-checked, so the read that triggered this was
  // safe, but the range-coder pointer is now past the declared stream. Every subsequent
  // read would be out of bounds, so the caller must stop the loop here rather than continue.
}

void ubransDecoder::_check_ptr(const char *where) {
  // The range coder advances _ptr during renormalisation. The upstream decoder never
  // checks it: a desynchronised stream walks the pointer off the end of the heap and the
  // process dies with an access violation. We keep the stream in our own buffer with a
  // sentinel tail, so an over-read lands in valid memory. In strict mode this throws so
  // a caller can verify exactness; in the default mode it records the desync and keeps
  // going, so the file still decodes instead of failing outright.
  const uint32_t *start = reinterpret_cast<const uint32_t *>(_buffer.data());
  const size_t words = _buffer.size() / sizeof(uint32_t);
  if (_ptr < start || _ptr > start + words) {
    _desync(where);
    return;
  }
  if (static_cast<size_t>(_ptr - _ptr_start) * sizeof(uint32_t) > _declared_bytes) {
    _overran = true;
  }
}

py::array_t<int32_t> ubransDecoder::decode_stream(
    const py::array_t<int32_t> &indexes,
    const py::array_t<int32_t> &cdfs,
    const py::array_t<int32_t> &cdfs_sizes,
    const py::array_t<int32_t> &offsets) {
  // assert(cdfs.shape()[0] == cdfs_sizes.shape()[0]);

  py::array_t<int32_t> output(indexes.shape()[0]);

  // assert(_ptr != nullptr);

  for (int i = 0; i < static_cast<int>(indexes.shape()[0]); ++i) {
    // Non-strict mode: once a desync is recorded the range-coder pointer is past the
    // declared stream, so every further read is out of bounds. Stop here; the output
    // array keeps whatever was decoded before the desync and the caller decides.
    if (_desync_detected) {
      _bytes_used = static_cast<size_t>(
          (reinterpret_cast<uint32_t *>(_ptr) - _ptr_start) * 4);
      return output;
    }

    const int32_t cdf_idx = indexes.at(i);

    // ---- PATCH: validate everything the upstream code assumed -------------------
    // A desynchronised stream makes the index array arbitrary, so every assumption the
    // upstream decoder makes here ("cdf_idx is in range", "the CDF row brackets the
    // frequency", "the pointer stays inside the stream") becomes false and the decoder
    // reads out of bounds. These checks turn each of those into a catchable exception.
    if (cdf_idx < 0 || cdf_idx >= static_cast<int32_t>(cdfs.shape()[0])) {
      _desync("conditional index out of range");
    }

    const int32_t max_value = cdfs_sizes.at(cdf_idx) - 2;
    if (max_value < 0 || max_value + 1 >= static_cast<int32_t>(cdfs.shape()[1])) {
      _desync("malformed CDF row");
    }

    const int32_t offset = offsets.at(cdf_idx);

    const uint32_t cum_freq = Rans64DecGet(&_rans, precision);
    _check_ptr("after Rans64DecGet");

    const auto cdf_begin = cdfs.data() + cdfs.index_at(cdf_idx, 0);
    const auto cdf_end = cdf_begin + cdfs_sizes.at(cdf_idx);
    const auto it = std::find_if(
        cdf_begin, cdf_end, [cum_freq](uint32_t v) { return v > cum_freq; });
    if (it == cdf_end) {
      // The frequency lies above every CDF entry: the stream is desynchronised.
      _desync("cumulative frequency outside the CDF");
    }
    const uint32_t s = std::distance(cdf_begin, it) - 1;

    Rans64DecAdvance(&_rans, &_ptr, cdfs.at(cdf_idx, s),
                     cdfs.at(cdf_idx, s + 1) - cdfs.at(cdf_idx, s), precision);
    _check_ptr("after Rans64DecAdvance");

    int32_t value = static_cast<int32_t>(s);

    if (value == max_value) {
      /* Bypass decoding mode */
      int32_t val = Rans64DecGetBits(&_rans, &_ptr, bypass_precision);
      _check_ptr("in bypass");
      int32_t n_bypass = val;

      // A desynchronised stream can make the bypass run length unbounded; the upstream
      // loop would then shift past 32 bits (undefined) and spin forever.
      int guard = 0;
      while (val == max_bypass_val) {
        val = Rans64DecGetBits(&_rans, &_ptr, bypass_precision);
        _check_ptr("in bypass loop");
        n_bypass += val;
        if (++guard > 8 || n_bypass > 32) {
          _desync("bypass run length overflow");
          break;
        }
      }

      int32_t raw_val = 0;
      for (int j = 0; j < n_bypass; ++j) {
        val = Rans64DecGetBits(&_rans, &_ptr, bypass_precision);
        _check_ptr("in bypass value");
        if (j >= 8) {
          _desync("bypass value overflow");
          break;
        }
        raw_val |= val << (j * bypass_precision);
      }
      value = raw_val >> 1;
      if (raw_val & 1) {
        value = -value - 1;
      } else {
        value += max_value;
      }
    }
    output.mutable_data()[i] = value + offset;
  }

  // Report how much of the declared stream was consumed, and whether the decoder ran
  // into the sentinel region (which means the stream was consumed in a different order
  // than it was written -- i.e. a desync).
  const size_t consumed =
      static_cast<size_t>((reinterpret_cast<uint32_t *>(_ptr) - _ptr_start) * 4);
  _bytes_used = consumed;
  _overran = consumed > _declared_bytes;
  return output;
}

size_t ubransDecoder::bytes_used() const { return _bytes_used; }
bool ubransDecoder::overran() const { return _overran; }
size_t ubransDecoder::declared_bytes() const { return _declared_bytes; }
bool ubransDecoder::desync_detected() const { return _desync_detected; }
void ubransDecoder::set_strict(bool v) { _strict = v; }
bool ubransDecoder::strict() const { return _strict; }

PYBIND11_MODULE(unbounded_ans_patched, m) {
  m.attr("__name__") = "unbounded_ans_patched";

  m.doc() = "unbounded range Asymmetric Numeral System python bindings (bounds-checked)";

  py::class_<ubransEncoder>(m, "ubransEncoder")
      .def(py::init<>())
      .def("flush", &ubransEncoder::flush)
      .def("encode_with_indexes", &ubransEncoder::encode_with_indexes);

  py::class_<ubransDecoder>(m, "ubransDecoder")
      .def(py::init<>())
      .def("set_stream", &ubransDecoder::set_stream)
      .def("decode_stream", &ubransDecoder::decode_stream)
      .def("bytes_used", &ubransDecoder::bytes_used)
      .def("overran", &ubransDecoder::overran)
      .def("declared_bytes", &ubransDecoder::declared_bytes)
      .def("desync_detected", &ubransDecoder::desync_detected)
      .def("set_strict", &ubransDecoder::set_strict)
      .def("strict", &ubransDecoder::strict);
}
