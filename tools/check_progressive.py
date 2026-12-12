"""IPG2 transport tests using raw callbacks, no encoder or GPU required."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import progressive as pg


def encode(raw, alpha, tile, w, h):
    tile.write_bytes(raw.read_bytes() + (alpha.read_bytes() if alpha else b""))


def decode(tile, raw, alpha, w, h):
    data = tile.read_bytes()
    if alpha:
        alpha.write_bytes(data[-2*w*h:])
        data = data[:-2*w*h]
    raw.write_bytes(data)


def pattern(n):
    return bytes(range(251)) * (n // 251) + bytes(range(n % 251))


class Progressive(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src, self.mask, self.packet, self.out, self.a = (Path(tmp.name)/n for n in "smpoa")

    def test_layouts(self):
        for rgb, w, h in [(True, 3841, 7), (False, 3843, 3), (False, 7, 2163), (True, 1, 2161)]:
            with self.subTest(rgb=rgb, w=w, h=h):
                size = 6*w*h if rgb else 2*w*h + 4*((w+1)//2)*((h+1)//2)
                color, mask = pattern(size), pattern(2*w*h)
                self.src.write_bytes(color)
                self.mask.write_bytes(mask)
                meta = pg.encode(self.src, self.mask, self.packet, w, h, rgb, True, encode)
                self.assertEqual(meta["tiles"], 2)
                self.assertEqual(pg.decode(self.packet, self.out, self.a, False, decode), meta)
                self.assertEqual(self.out.read_bytes(), color)
                self.assertEqual(self.a.read_bytes(), mask)
                pg.decode(self.packet, self.out, None, False, decode)
                expected = b"".join(color[i*6:i*6+6] + mask[i*2:i*2+2] for i in range(w*h)) if rgb else color+mask
                self.assertEqual(self.out.read_bytes(), expected)
                self.packet.write_bytes(self.packet.read_bytes()[:meta["preview_bytes"]])
                self.assertEqual(pg.decode(self.packet, self.out, self.a, True, decode), meta)
                step = (max(w, h)+511)//512
                def sample(data, width, height, b):
                    return b"".join(data[i*b:i*b+b] for y in range(0,height,step)
                                    for i in range(y*width,(y+1)*width,step))
                exp = sample(color, w, h, 6 if rgb else 2)
                if not rgb:
                    cw, ch = (w+1)//2, (h+1)//2
                    for offset in (2*w*h, 2*w*h+2*cw*ch):
                        exp += sample(color[offset:], cw, ch, 2)
                self.assertEqual(self.out.read_bytes(), exp)
                self.assertEqual(self.a.read_bytes(), sample(mask, w, h, 2))
                self.assertRaises(ValueError, pg.decode, self.packet, self.out, None, False, decode)

    def test_preview_during_encode(self):
        w, h = 3841, 2161
        self.src.write_bytes(pattern(2*w*h + 4*((w+1)//2)*((h+1)//2)))
        seen = []

        def put(raw, alpha, tile, tw, th):
            if len(seen) == 1:
                meta = pg.decode(self.packet, self.out, None, True, decode)
                self.assertEqual(self.packet.stat().st_size, meta["preview_bytes"])
                self.assertEqual(seen[0], (meta["preview_width"], meta["preview_height"]))
            seen.append((tw, th))
            encode(raw, alpha, tile, tw, th)

        pg.encode(self.src, None, self.packet, w, h, False, True, put)
        self.assertEqual(seen, [(481, 271), (3840, 2160), (1, 2160), (3840, 1), (1, 1)])
        pg.decode(self.packet, self.out, None, False, decode)
        self.assertEqual(self.out.read_bytes(), self.src.read_bytes())

    def test_limits(self):
        side = 262144
        tiles = list(pg._tiles(pg._info(side, side, 7)))
        self.assertEqual(tiles[0][2:4], (512, 512))
        self.assertEqual(len(tiles) - 1, 69 * 122)
        self.assertEqual(sum(w*h for _, _, w, h, step in tiles if step == 1), side**2)
        for layout in (pg.RGB, pg.YUV, pg.A16):
            pos, n, b = list(pg._rows(side, side, tiles[-1][:4], layout))[-1]
            self.assertEqual(pos + n*b, pg._size(side, side, layout))
        for w, h in [(262144, 1), (1, 262144)]:
            self.src.write_bytes(pattern(w*h*6))
            pg.encode(self.src, None, self.packet, w, h, True, False, encode)
            pg.decode(self.packet, self.out, None, False, decode)
            self.assertEqual(self.out.read_bytes(), self.src.read_bytes())
        for w, h in [(0, 1), (1, 262145), (262145, 1)]:
            self.assertRaisesRegex(ValueError, "dimensions", pg.encode, self.src, None, self.packet,
                                   w, h, True, False, encode)

    def test_output_conversion_and_errors(self):
        self.src.write_bytes(pattern(16*16*6))
        def convert(raw, alpha, tile, w, h):
            tile.write_bytes(pattern(w*h*3))
        pg.encode(self.src, None, self.packet, 16, 16, True, False, convert, output_rgb=False)
        pg.decode(self.packet, self.out, None, False, decode)
        self.assertEqual(self.out.read_bytes(), pattern(16*16*3))
        self.assertRaises(ValueError, pg.decode, self.packet, self.out, None, True, decode)
        self.assertRaises(ValueError, pg.decode, self.packet, self.out, self.a, False, decode)
        packet = self.packet.read_bytes()
        for bad in (packet[:10], packet[:-1], packet+b"x", packet[:-1]+bytes([packet[-1]^1])):
            self.packet.write_bytes(bad)
            self.assertRaises(ValueError, pg.decode, self.packet, self.out, None, False, decode)


if __name__ == "__main__":
    main()
