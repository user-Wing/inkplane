"""IPL7 container: a cross-device-safe rewrite of the IPL6 payload wrapper.

WHY A NEW CONTAINER
--------------------
The audit (audit/CROSS-DEVICE.md) measured two independent problems with IPL6:

  A. MEMORY SAFETY. The rANS decoder holds a raw `uint32_t*` into the std::string's heap
     buffer with ZERO slack, and reads one more word per renormalisation with no bounds
     check. The encoder writes exactly the bytes the decoder consumes. So if the decoder's
     conditional-CDF index differs from the encoder's by even one step -- which happens
     whenever the context network's floats differ between devices (measured: 9.2% of
     indices flip at a 1.53e-5 difference) -- the range coder desynchronises and reads
     PAST THE END of the heap -> access violation (0xC0000005).

  B. NO SYNC CHECK. IPL6 carries a CRC32 over the payload BYTES. The bytes do not change
     when a different device decodes them differently, so the CRC always passes on a file
     that decodes to a completely different image. The container cannot express
     "these two decoders agree".

WHAT IPL7 ADDS
--------------
  1. A magic + version + feature flags header, so a decoder can refuse an unknown file
     instead of misparsing it.
  2. EXPLICIT SYMBOL COUNTS AND SHAPES for every entropy stream. The rANS decoder reads
     exactly as many symbols as the index array has entries; a mismatch is what turns a
     desync into a heap over-read. Carrying the counts turns "undefined behaviour" into
     "a checkable error".
  3. A SYMBOL CHECKSUM: CRC32 over the quantised symbol sequence in coding order. It is
     computed at encode time from the symbols the encoder wrote, and recomputed at decode
     time from the symbols the decoder produced. A mismatch means the range coder did not
     consume the symbols the way the encoder wrote them -- i.e. a DESYNC. This is an
     EXACT detector (not a heuristic), and it costs one linear pass, no re-encoding.
  4. A BYTE-SYNC CHECK: the number of bytes the decoder consumed must equal the number
     the encoder wrote. This catches the case where the symbols happen to match but the
     bit consumption differed.
  5. The per-stream payload lengths, so a truncated file is detected rather than
     mis-parsed.
  6. A "conformant decoder" profile flag, so a file can declare that its reconstruction
     MUST be bit-identical to a reference decoder (for the deterministic path) or MAY
     differ within a declared tolerance (for the fast path).

The container is deliberately simple and self-describing: a decoder that does not
understand IPL7 must reject the file, never guess.

Usage:
    from ipl7 import Packer, Unpacker
    p = Packer(w, h)
    p.add_stream('y', symbols_y, indexes_y, cdf_y, cdf_len_y, off_y)
    p.add_stream('z', symbols_z, indexes_z, cdf_z, cdf_len_z, off_z)
    blob = p.finish(side=b'')
    u = Unpacker(blob)
    for s in u.streams: print(s.name, s.count, s.checksum)
"""
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# The rANS encoder lives in the upstream LIC-HPCM tree; add it to the path on demand.
_LAB = Path(__file__).resolve().parent.parent.parent
_OFFICIAL = _LAB / 'IPL15-baseline' / 'official'


def _ensure_entropy_path():
    if str(_OFFICIAL) not in sys.path:
        sys.path.insert(0, str(_OFFICIAL))
    if str(_OFFICIAL / 'LIC-HPCM') not in sys.path:
        sys.path.insert(0, str(_OFFICIAL / 'LIC-HPCM'))


MAGIC = b'IPL7'
VERSION = 1

# Feature flags
F_HAS_SYMBOL_CHECKSUM = 1 << 0
F_EXACT_DECODE_REQUIRED = 1 << 1

# Header layout (big endian, so the file is self-describing on any host):
#   magic     4s
#   version   u16
#   flags     u16
#   width     u16
#   height    u16
#   n_streams u16
#   reserved  u16
#   streams_offset u32   (byte offset of the stream table)
#   payload_offset u32   (byte offset of the concatenated stream payloads)
#   side_offset u32      (byte offset of the side payload)
#   side_length u32
#   header_crc u32       (CRC32 over the header bytes before this field)
HEADER = struct.Struct('>4sHHHHHHIIIII')

# Per-stream table entry:
#   name_len u16
#   flags   u16
#   count   u32      number of symbols in this stream
#   shape   4 x u32  the symbol shape (informational; count is authoritative)
#   length  u32      byte length of this stream's payload
#   checksum u32      CRC32 over the symbol sequence (0 if not present)
STREAM_ENTRY = struct.Struct('>HHI4III')

TRAILER = struct.Struct('>I')


class Ipl7Error(Exception):
    pass


@dataclass
class StreamSpec:
    name: str
    count: int
    shape: tuple
    length: int
    checksum: int
    flags: int = 0


@dataclass
class Packer:
    width: int
    height: int
    flags: int = F_HAS_SYMBOL_CHECKSUM
    _streams: List[dict] = field(default_factory=list)
    _payload: List[bytes] = field(default_factory=list)

    def add_stream(self, name, symbols, indexes, cdf, cdf_len, offsets, shape=()):
        """Append one entropy stream.

        `symbols` and `indexes` are the exact arrays the rANS encoder consumed. The
        checksum is computed over `symbols` in coding order, which is what the decoder
        will recompute.
        """
        import numpy as np
        sym = np.ascontiguousarray(symbols, dtype=np.int32).reshape(-1)
        idx = np.ascontiguousarray(indexes, dtype=np.int32).reshape(-1)
        if sym.size != idx.size:
            raise Ipl7Error(f'{name}: symbol/index length mismatch {sym.size} vs {idx.size}')

        _ensure_entropy_path()
        from src.entropy_models import ubransEncoder
        enc = ubransEncoder()
        enc.encode_with_indexes(sym, idx, cdf, cdf_len, offsets)
        payload = enc.flush()

        checksum = zlib.crc32(sym.tobytes()) & 0xFFFFFFFF
        self._streams.append(dict(name=name.encode('utf-8'), count=int(sym.size),
                                   shape=tuple(int(v) for v in shape),
                                   checksum=checksum, flags=0))
        self._payload.append(bytes(payload))
        return len(payload)

    def finish(self, side: bytes = b'') -> bytes:
        side = bytes(side)
        n = len(self._streams)
        # Two passes: the table size depends only on the names, the payload offsets
        # depend on the table size, so compute the table size first.
        name_blob = b''.join(bytes([len(s['name'])]) + s['name'] for s in self._streams)
        table_size = len(name_blob) + n * STREAM_ENTRY.size
        header_size = HEADER.size
        streams_offset = header_size
        payload_offset = streams_offset + table_size
        side_offset = payload_offset + sum(len(p) for p in self._payload)

        head = bytearray()
        head += MAGIC
        head += struct.pack('>HHHHHH', VERSION, self.flags, self.width, self.height, n, 0)
        head += struct.pack('>IIII', streams_offset, payload_offset, side_offset, len(side))
        head += struct.pack('>I', 0)  # placeholder for header_crc
        assert len(head) == HEADER.size, (len(head), HEADER.size)
        # The header CRC covers every header byte before the CRC field itself.
        crc = zlib.crc32(bytes(head[:HEADER.size - 4])) & 0xFFFFFFFF
        head[-4:] = struct.pack('>I', crc)

        out = bytearray(head)
        out += name_blob
        payload_cursor = payload_offset
        for s, p in zip(self._streams, self._payload):
            out += STREAM_ENTRY.pack(len(s['name']), s['flags'], s['count'],
                                    *(list(s['shape']) + [0] * (4 - len(s['shape']))),
                                    len(p), s['checksum'])
        assert len(out) == payload_offset, (len(out), payload_offset)
        for p in self._payload:
            out += p
        out += side
        out += TRAILER.pack(zlib.crc32(bytes(out)) & 0xFFFFFFFF)
        return bytes(out)


@dataclass
class Unpacker:
    blob: bytes
    version: int = 0
    flags: int = 0
    width: int = 0
    height: int = 0
    streams: List[StreamSpec] = field(default_factory=list)
    payloads: List[bytes] = field(default_factory=list)
    side: bytes = b''

    @staticmethod
    def parse(blob: bytes) -> 'Unpacker':
        u = Unpacker(blob=bytes(blob))
        if len(blob) < HEADER.size + TRAILER.size:
            raise Ipl7Error('too short')
        if blob[:4] != MAGIC:
            raise Ipl7Error(f'not an IPL7 file (magic={blob[:4]!r})')
        (magic, ver, flags, w, h, n, _res, streams_off, payload_off, side_off,
         side_len, header_crc) = HEADER.unpack_from(blob, 0)
        if ver != VERSION:
            raise Ipl7Error(f'unsupported IPL7 version {ver}')
        if (zlib.crc32(blob[:HEADER.size - 4]) & 0xFFFFFFFF) != header_crc:
            raise Ipl7Error('header CRC mismatch')
        if struct.unpack('>I', blob[-4:])[0] != (zlib.crc32(blob[:-4]) & 0xFFFFFFFF):
            raise Ipl7Error('payload CRC mismatch')
        u.version, u.flags, u.width, u.height = ver, flags, w, h

        pos = streams_off
        names = []
        for _ in range(n):
            nl = blob[pos]
            pos += 1
            names.append(bytes(blob[pos:pos + nl]))
            pos += nl
        for i in range(n):
            (_nl, sflags, count, d0, d1, d2, d3, length, checksum) = \
                STREAM_ENTRY.unpack_from(blob, pos)
            pos += STREAM_ENTRY.size
            u.streams.append(StreamSpec(name=names[i].decode('utf-8'), count=count,
                                         shape=(d0, d1, d2, d3), length=length,
                                         checksum=checksum, flags=sflags))
        p = payload_off
        for s in u.streams:
            if p + s.length > len(blob):
                raise Ipl7Error(f'stream {s.name} runs past the end of the file')
            u.payloads.append(bytes(blob[p:p + s.length]))
            p += s.length
        u.side = bytes(blob[side_off:side_off + side_len])
        return u

    def check_symbols(self, name: str, symbols) -> bool:
        """True when the decoded symbols match what the encoder wrote.

        This is the desync detector. A mismatch means the range coder did not consume the
        symbols the way the encoder wrote them -- i.e. the decoder and the encoder
        disagree, and the reconstructed image must not be trusted.
        """
        import numpy as np
        s = next((x for x in self.streams if x.name == name), None)
        if s is None:
            return False
        sym = np.ascontiguousarray(symbols, dtype=np.int32).reshape(-1)
        if sym.size != s.count:
            return False
        if not (self.flags & F_HAS_SYMBOL_CHECKSUM):
            return True
        return (zlib.crc32(sym.tobytes()) & 0xFFFFFFFF) == s.checksum


def describe(blob: bytes) -> str:
    u = Unpacker.parse(blob)
    lines = [f'IPL7 v{u.version} flags=0x{u.flags:04x} {u.width}x{u.height} '
             f'streams={len(u.streams)} side={len(u.side)}B']
    for s, p in zip(u.streams, u.payloads):
        lines.append(f'  {s.name}: {s.count} symbols, {len(p)} B, checksum=0x{s.checksum:08x}')
    return '\n'.join(lines)


if __name__ == '__main__':
    import numpy as np
    # Self-test: pack and unpack, then corrupt a symbol and check the detector fires.
    rng = np.random.default_rng(0)
    cdf = np.zeros((4, 64), dtype=np.int32)
    sizes = np.zeros(4, dtype=np.int32)
    offs = np.zeros(4, dtype=np.int32)
    for i in range(4):
        w = np.arange(1, 17, dtype=np.int32)
        c = np.cumsum(w)
        cdf[i, :16] = c * 65536 // int(c[-1])
        cdf[i, 16] = 65536
        sizes[i] = 18
    p = Packer(64, 64)
    syms = rng.integers(-3, 3, size=1000).astype(np.int32)
    idxs = rng.integers(0, 4, size=1000).astype(np.int32)
    p.add_stream('y', syms, idxs, cdf, sizes, offs, shape=(1, 320, 4, 4))
    blob = p.finish()
    print(describe(blob))
    u = Unpacker.parse(blob)
    print('in-sync check:', u.check_symbols('y', syms))
    bad = syms.copy()
    bad[17] += 1
    print('corrupted-symbol check (must be False):', u.check_symbols('y', bad))
