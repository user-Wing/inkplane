"""Offline curve and I1 payload tests without neural weights."""
from hashlib import sha256
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipl_adaptive as adaptive
import ipl_content
import ipl_contour
import ipl_texture as texture
from ipl_select import at93, choose_v1, select93, select_v1, v1_rate, warning


def pair(name, size):
    common = dict(id="src", route=name, rmse_y=1., u=1., v=1., line=1., glint=1.,
                  p99=1., dark=1., seam=1., rim=1., cambi=0.)
    return [dict(common, file=size, v1=91), dict(common, file=4*size, v1=95)]


class Adaptive(unittest.TestCase):
    def test_surface_order_and_peak(self):
        x = np.arange(32, dtype="<i2")
        y = np.tile(np.concatenate((x*0+500, x+320, (x-15)**2+300, x*0+512)), (32, 1))
        y[1, -1] += 100
        uv = np.full((16, 64), 512, "<i2")
        data, counts = ipl_content.fit_fields(y, uv, uv, 32)
        self.assertEqual(counts[0], [1, 1, 1, 1])
        self.assertEqual(data, y.tobytes()+uv.tobytes()*2)

    def test_copy_requires_repetition_and_blur_keeps_guard(self):
        y = np.full((96, 96), 450, "<i2")
        y[2, 3] = 700
        flags = dict(diffuse=False, shadow=False, sparse_color=False, texture=False)
        self.assertNotIn("p1-ibc", adaptive.shortlist(y, content=flags))
        y[18, 19] = 700
        self.assertIn("p1-ibc", adaptive.shortlist(y, content=flags))
        self.assertEqual(adaptive.shortlist(y, content=dict(flags, diffuse=True)), ["p1-color"])
        src = np.full(adaptive.N*3//2, 512, "<i2")
        src[0] = 800
        error = adaptive.controls(src, diffuse=True)(np.full_like(src, 512))
        self.assertGreater(error["line"], 0)
        self.assertGreater(error["strong"], 0)

    def test_p2_field_gates(self):
        options = adaptive.uhd._pipe_options
        plain, copy = options("p2-region"), options("p2-copy-template")
        for cfg in (plain, copy):
            self.assertTrue(int(cfg["INK_X_MASK"]) & (1 << 22))
            self.assertEqual((cfg["INK_X_AQ"], cfg["INK_WIDE_BANK"]), ("5", "0"))
        self.assertEqual(int(copy["INK_X_MASK"]) & 0xe000, 0xe000)
        self.assertEqual(int(plain["INK_X_MASK"]) & 0xe000, 0)
        self.assertEqual(copy["INKPLANE_SPEED_BUDGET"], "2")
        blur = options("p2-smooth")
        self.assertEqual(int(blur["INK_ROUTE"]) & 64, 0)
        self.assertEqual((blur["INK_LINE_Y"],blur["INK_FINISH"]), ("-256", "3"))

    def test_regional_aq_reaches_native_options(self):
        uhd = adaptive.uhd
        with TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "source").write_bytes(b"")
            # Stop at the native boundary. No P1 encode in this regression.
            with (patch.object(uhd, "color_policy", return_value="reverse"),
                  patch.object(uhd, "_p1_post", side_effect=StopIteration) as post,
                  self.assertRaises(StopIteration)):
                uhd._ties(work, 80, "cpu", pure=True, direct=True)
            cfg = post.call_args.args[3]
            self.assertEqual((cfg["INK_FIELD_MASK"],cfg["INK_X_AQ"]), ("31","5"))
            self.assertTrue(int(cfg["INK_X_MASK"]) & (1 << 22))
            self.assertEqual(cfg["INK_X_REGIONAL"], "1")

    def test_fast_field_choice(self):
        y = np.zeros((96, 96), "<i2")
        y[3, 3] = y[19, 19] = 400
        flags = dict(diffuse=False, shadow=False, sparse_color=False, texture=False)
        result = adaptive.field_candidate(y, (), flags, b"field")
        self.assertTrue(result[1].startswith("p2-copy"))
        self.assertEqual(adaptive.field_candidate(y, (), dict(flags, diffuse=True), b"field")[1], "p2-smooth")

    def test_choose_v1_requires_anchor_and_guard(self):
        start = dict(id="src", src="sha", target=93, method="old", line=1., bytes=100)
        def curve(name, size, line):
            return [dict(p, src="sha", line=line) for p in pair(name, size)]
        entries = [curve("cheap", 20, 1.1), curve("safe", 40, .98)]
        self.assertIs(choose_v1(start, entries, "p2")[0], start)
        entries.append(curve("p2", 70, .95))
        best, candidates, limit = choose_v1(start, entries, "p2")
        self.assertEqual(best["method"], "safe")
        self.assertEqual([c["reason"] for c in candidates], ["line", "chosen", "size"])
        self.assertAlmostEqual(limit, .95 * 10**.025)
        with self.assertRaises(ValueError):
            choose_v1(dict(start, src="other"), entries, "p2")

    def test_chroma_cells_preserve_edges_and_choose_all_directions(self):
        src = np.full(adaptive.N*3//2, 512, "<i2")
        y = src[:adaptive.N].reshape(2160, 3840)
        u, v = src[adaptive.N:].reshape(2, 1080, 1920)
        u[:4, :4] += np.arange(4)*4
        u[:4, 4:8] += np.repeat(np.repeat([[4, 0], [0, 4]], 2, 0), 2, 1)
        u[:4, 8:12] += np.arange(4)[:, None]*4
        v[:4, 12:16] += np.arange(16).reshape(4, 4)
        y[0, 24] = 900
        raw, counts = ipl_content.sample_chroma(src)
        self.assertEqual(counts, [270*480-3, 1, 1])
        self.assertEqual(raw, src.tobytes())
        u[20:24, 20:24] = 600
        u[22, 22] = 512
        self.assertEqual(ipl_content.sample_chroma(src)[0], src.tobytes())

    def test_content_probes_do_not_exempt_dark_or_thin_lines(self):
        y = np.zeros((2160, 3840), "<i2")
        uv = np.full((2, 1080, 1920), 512, "<i2")
        y[::16, :] = 50
        flags = ipl_content.analyze(y, *uv)
        self.assertTrue(flags["shadow"])
        self.assertFalse(flags["diffuse"])
        y[:] = 512
        y[:, 900] = 100
        uv[0, :, 446:450] = 740
        flags = ipl_content.analyze(y, *uv)
        self.assertFalse(flags["diffuse"])
        self.assertTrue(flags["sparse_color"])
        self.assertTrue(flags["edge_color"])
        self.assertFalse(flags["shadow"])

    def test_contour_roundtrip_and_side_validation(self):
        src = np.full(adaptive.N*3//2, 512, "<i2")
        y = src[:adaptive.N].reshape(2160, 3840)
        y[256:280, 64:72] = 940
        mask = adaptive.line_mask(y)
        base = src.copy()
        base[:adaptive.N].reshape(y.shape)[mask] -= 6
        side = ipl_contour.fit(base, src, mask)
        out = np.frombuffer(ipl_contour.apply(base.tobytes(), side), "<i2")
        self.assertLess(abs(out-src).sum(), abs(base-src).sum())
        np.testing.assert_array_equal(out[adaptive.N:], src[adaptive.N:])
        for invalid in (side[:-1], side+b"x", b"\x80"+side[1:]):
            with self.assertRaises(ValueError):
                ipl_contour.apply(base.tobytes(), invalid)

    def test_tool_shortlist(self):
        y = np.zeros((2160, 3840), dtype='<i2')
        self.assertIn("p1-color", adaptive.shortlist(y))
        self.assertIn("p1-ties", adaptive.shortlist(y))
        y[:, 8::16] = 900
        y[:, 11::16] = 900
        self.assertIn("fine-template", adaptive.shortlist(y))
        self.assertIn("edge-template", adaptive.shortlist(y))
        self.assertEqual(adaptive.tools(980, 25, 11, .07, False), ["p1-color"])
        self.assertEqual(adaptive.tools(950, 5, 2, .017, False), ["p1-color", "p1-pure"])
        self.assertIn("p1-color", adaptive.tools(982, 8.79, 5.23, .0061, False))

    def test_bilateral_line_priority(self):
        y = np.full((96, 96), 500, dtype="<i2")
        y[:, 3] = 507
        self.assertNotIn("p1-ibc", adaptive.shortlist(y))
        chroma = np.full((48, 48), 512, dtype="<i2")
        chroma[:, 25:] = 780
        self.assertIn("p1-ibc", adaptive.shortlist(y, (chroma,)))
        y[:, 19] = 800
        y[40:] -= 220
        weight = adaptive.line_contrast(y)
        self.assertEqual((weight[10, 3], weight[10, 19], weight[40, 50]), (7, 300, 220))
        self.assertIn("p1-ibc", adaptive.shortlist(y))
        ref = dict(pair("ref", 1)[0], strong=1.)
        self.assertEqual(warning(dict(ref, strong=1.2), ref), ["strong"])

    def test_color_before_r5_and_neural_on_vulkan(self):
        import ipl_planes
        session = SimpleNamespace(requested="vulkan", devices=set())
        opts = SimpleNamespace(mode="fusion", preset="i1", depth=10, pix_fmt="yuv420",
                               colorspace="yuv", crf=36, dynamic=True)
        src = np.broadcast_to(np.int16(0), adaptive.N*3//2)
        y = src[:adaptive.N].reshape(adaptive.H, adaptive.W)
        events = []

        def encode(raw, q, name, device):
            events.append((name, q, device))
            return (b"ICRH" + bytes(20) if name == "p1-color" else b"IPR5" + bytes(40)), dict(device=device)

        def decode(packet, **kwargs):
            events.append(packet[:4])
            # The smaller color packet violates line protection. Its R5 version passes.
            return int(packet.startswith(b"ICRH")).to_bytes(2, "little")

        def mix(work, engine, command, source, dest):
            self.assertEqual(command, "color-mix")
            (work/dest).write_bytes((work/source).read_bytes())

        def score(rec):
            return dict(pair("ref", 1)[0], line=1. + rec[0])

        with (TemporaryDirectory() as tmp, patch.object(ipl_planes, "write_planes"),
              patch.object(np, "fromfile", return_value=src), patch.object(adaptive, "controls", return_value=score),
              patch.object(adaptive.uhd, "encode", encode), patch.object(adaptive.uhd, "decode", decode),
              patch.object(adaptive.uhd, "_run", mix), patch("ipl_local.available", return_value=False),
              patch.object(adaptive.fusion, "encode", side_effect=lambda *a, **kw: events.append("neural"))):
            packet, = ipl_planes.encode_tile(session, Path(tmp), [y], opts)
        self.assertEqual(events, [("p1-color", 46, "cpu"), ("preset2", 45, "vulkan"), b"IPR5",
                                  ("fine-r5", 45, "vulkan"), b"ICRH", b"IRP5",
                                  ("fine-template", 45, "vulkan"), ("edge-template", 45, "vulkan"),
                                  "neural", "neural"])
        self.assertEqual(session.devices, {"cpu", "vulkan"})
        self.assertEqual(adaptive.unwrap(packet)[1][:6], b"IRP5" + (46).to_bytes(2, "little"))

    def test_native_v1_rate(self):
        a, b = pair("full", 80)
        b["v1"] = 97
        c = dict(a, v1=93, file=160, line=2.)
        self.assertEqual(v1_rate([a, b, c], 93), (160, c, c))
        self.assertEqual(v1_rate([dict(c, line=None), c], 93), (160, c, c))
        price, lo, hi = v1_rate([a, b, c], 95)
        self.assertEqual((lo, hi), (c, b))
        self.assertAlmostEqual(price, (160*320)**.5)
        self.assertIsNone(v1_rate([a, dict(b, v1=97.1)], 95))
        self.assertIsNone(v1_rate([a, dict(b, file=70)], 95))
        for key in ("id", "src", "route"):
            with self.assertRaises(ValueError):
                v1_rate([a, dict(b, **{key: "different"})], 95)

    def test_edge_template_retries_once_after_rejection(self):
        src = np.broadcast_to(np.int16(0), adaptive.N*3//2)
        session = SimpleNamespace(requested="cpu", devices=set(), convert=None)
        steps = []
        def detail(path, q, mode):
            if mode == "edge-template":
                steps.append(q)
                return b"IPR5" + q.to_bytes(2, "little") + bytes(16)
            return b"IPR5" + bytes(48)
        def score(rec):
            return dict(pair("ref", 1)[0], line=2. if rec[0] == 61 else 1.)
        with (patch.object(np, "fromfile", return_value=src),
              patch.object(adaptive, "controls", return_value=score),
              patch.object(adaptive, "shortlist", return_value=["edge-template"]),
              patch.object(adaptive.uhd, "decode", side_effect=lambda p, **kw: p[4:6]),
              patch.object(adaptive.fusion, "encode", return_value=False)):
            result = adaptive.encode(session, None, None, None, 61, True, detail)
        self.assertEqual(steps, [61, 59])
        self.assertEqual(adaptive.unwrap(result)[1][4:6], (59).to_bytes(2, "little"))

    def test_native_v1_selection(self):
        a = dict(id="src", target=95, method="a", bytes=120, line=2, rmse_y=45)
        b = dict(a, method="b", bytes=123, line=1, rmse_y=1)
        self.assertIsNone(select_v1([]))
        self.assertIs(select_v1([b, a]), a)
        b["bytes"] = a["bytes"]
        self.assertIs(select_v1([a, b, dict(a, line=None)]), b)
        for change in (dict(id="other"), dict(target=93)):
            with self.assertRaises(ValueError):
                select_v1([a, {**b, **change}])

    def test_native_v1_line_guard(self):
        ref = dict(id="src", target=95, method="p2", bytes=123, line=1.)
        small = dict(ref, method="small", bytes=80, line=1.06)
        safe = dict(ref, method="safe", bytes=90, line=1.05)
        self.assertIs(select_v1([small, safe, ref], line_reference=ref), safe)
        for err in (None, "", float("nan"), 1.06):
            self.assertIsNone(select_v1([dict(small, line=err)], line_reference=ref))
        for change in (dict(target=93), dict(id="other"), dict(line=None)):
            with self.assertRaises(ValueError):
                select_v1([safe], line_reference={**ref, **change})

    def test_rate(self):
        a, b = pair("a", 80)
        self.assertAlmostEqual(at93((a, b))["file"], 160)
        for change in (dict(route="b"), dict(id="new"), dict(v1=95.1), dict(v1=92), dict(file=50)):
            with self.assertRaises(ValueError):
                at93((a, {**b, **change}))

    def test_template_search_preserves_fine_mask_and_r5(self):
        uhd = adaptive.uhd
        def emit(work, name, command, device, *args, options, stdin):
            self.assertEqual(options["INKPLANE_SPEED_BUDGET"], "2")
            self.assertEqual(options["INK_X_MASK"], uhd.COMMON["INK_X_MASK"])
            self.assertEqual(options["INK_P2_ENTROPY"], "1")
            self.assertEqual(options.get("INK_X_EDGE_RD"), expected)
            (work / "packet").write_bytes(b"ICRT" + bytes(20))
            return b"{}"
        with TemporaryDirectory() as tmp, patch.object(uhd, "_run", emit):
            for mode, expected in (("edge-template", "192"), ("fine-template", None)):
                pkt, _ = uhd._pipe(Path(tmp), 90, mode, "cpu")
                self.assertEqual(pkt[:4], b"IPR5")
        self.assertEqual(uhd._pipe_options("fine-r5")["INKPLANE_SPEED_BUDGET"], "4")

    def test_line_mask_includes_horizontal_edges_and_borders(self):
        y = np.zeros((5, 6), dtype="<i2")
        y[0] = 80
        y[3:] = 81
        np.testing.assert_array_equal(adaptive.line_mask(y), np.isin(np.indices(y.shape)[0], [2, 3]))
        y[0] = 81
        self.assertTrue(adaptive.line_mask(y)[0, 0])

    def test_guard(self):
        ref, target, unsafe = pair("ref", 200), pair("t", 190), pair("x", 50)
        unsafe[1]["v"] *= 1.02
        win, real, smallest, flags = select93(ref, [target, unsafe])
        self.assertEqual((win, real, smallest), (target, target[1], unsafe))
        self.assertEqual(flags["x"], ([], ["v"]))
        self.assertEqual(warning({**ref[0], "cambi": .031, "line": 1.1}, ref[0]), ["line", "cambi"])
        del target[1]["rim"]
        self.assertEqual(select93(ref, [target])[0], ref)

    def test_multiple_file_trials_can_skip_oversized_base(self):
        fusion = adaptive.fusion
        session = fusion.Session("cpu")
        jobs = []

        def run(job, src, dst):
            self.assertFalse(dst.exists())
            jobs.append(job)
            dst.write_bytes(b"N17B" + bytes(500))

        session.run = run
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            for step in (150, 95):
                (work / "full.rgb16").touch()
                accepted = fusion.encode(session, work/"source.rgb16", work/"out", work,
                                         fusion.W, fusion.H, 90, True, True, None,
                                         neural_step=step, admit_base=lambda data: len(data) < 500)
                self.assertFalse(accepted)
                self.assertFalse((work / "full.rgb16").exists())
            self.assertEqual(jobs, ["encode:150", "encode:95"])

    def test_detail_tags(self):
        base = np.full(adaptive.N*3//2, 512, dtype="<i2")
        raw = b"IPJ3" + bytes(range(32))
        path = unittest.mock.Mock()
        with patch.object(adaptive.np, "fromfile", return_value=base):
            for tag in (2, 3):
                _, restored, combine = adaptive.unwrap(adaptive.wrap(tag, raw))
                self.assertEqual(restored, raw)
                self.assertEqual(combine(path, base.tobytes()), base.tobytes())
            payload = adaptive.wrap(0, raw)
            wire = bytes([32]) + bytes(240) + payload[1:]
            _, restored, combine = adaptive.unwrap(wire)
            self.assertEqual(restored, raw)
            self.assertEqual(combine(path, base.tobytes()), base.tobytes())

    def test_compact_ipj_crc(self):
        fusion, hyper = adaptive.fusion, adaptive.ipl_hyper
        z, y, packed = bytes(64), bytes(8), bytes(40)
        net = struct.pack("<4sII", b"N17R", len(z), len(y)) + sha256(z+y).digest() + bytes(384) + z + y
        side = bytes(468)

        def transcode(data, capacity, unpack):
            self.assertEqual(data, packed if unpack else z)
            return z if unpack else packed

        with TemporaryDirectory() as tmp, patch.object(hyper, "_transcode", transcode):
            path = Path(tmp)/"tile.ipl"
            compact = hyper.squeeze(net)
            self.assertEqual(compact[:4], b"IZP1")
            short = hyper.short_header(net)
            self.assertEqual(short[:4], b"N17S")
            self.assertEqual(short[44:76], sha256(net[:428]).digest())
            self.assertEqual(short[76:], net[428:])
            self.assertEqual(hyper.short_header(short), short)
            self.assertEqual(len(compact) - len(hyper.squeeze(short)), 352)
            fusion.pack(path, fusion.W, fusion.H, short, bytes(fusion.LOCAL_SIZE))
            ipj = path.read_bytes()
            self.assertEqual(ipj[:4], b"IPJ4")
            _, restored, _ = adaptive.unwrap(adaptive.wrap(0, ipj, hyper.squeeze(short)))
            self.assertEqual(restored, ipj)
            self.assertEqual(fusion.unpack(path)[2], short)
            for magic, detail in ((b"IPJ1", b""), (b"IPJ3", b"IPR5"+bytes(16))):
                fusion.pack(path, fusion.W, fusion.H, net, side, detail, uhd_detail=bool(detail))
                raw = path.read_bytes()
                self.assertEqual(raw[:4], magic)
                wire = adaptive.wrap(0, raw, compact)
                self.assertEqual(len(wire), 1 + len(raw) - len(net) + len(compact))
                _, restored, _ = adaptive.unwrap(wire)
                self.assertEqual(restored, raw)
                path.write_bytes(restored)
                self.assertEqual(fusion.unpack(path), (fusion.W, fusion.H, net, side, detail))
                # I1 carries the original IPJ checksum directly after the selector.
                damaged = wire[:1] + bytes([wire[1] ^ 1]) + wire[2:]
                path.write_bytes(adaptive.unwrap(damaged)[1])
                with self.assertRaisesRegex(ValueError, "CRC"):
                    fusion.unpack(path)

    def test_color_fields_before_native_skip(self):
        uhd = adaptive.uhd
        masks = []

        def emit(work, engine, command, *args, options=None):
            self.assertEqual(engine, "pipe")
            if command in ("enc-fine-d3d12", "enc-fine"):
                self.assertEqual(args[3:5], (1, 1))
                self.assertEqual(options["INK_X_JOINT_CFL"], "1")
                self.assertEqual((options["INK_X_SURFACE"], options["INK_FIELD_LIMIT"]), ("3", "256"))
                self.assertNotIn("INK_X_REVERSE_QUANT", options)
                masks.append(options["INK_FIELD_MASK"])
            if command == "compact-header":
                size = 20 if masks[-1] == "31" else 17
                (work / "short").write_bytes(b"ICRE" + bytes(size))

        with TemporaryDirectory() as tmp, patch.object(uhd, "_run", emit):
            self.assertEqual(uhd._color(Path(tmp), 63, "auto")[0], b"ICRH" + bytes(20))
            self.assertEqual(masks, ["31"])
            self.assertEqual(uhd._color(Path(tmp), 64, "d3d12")[0], b"ICRH" + bytes(20))
            self.assertEqual(masks, ["31", "31"])
            self.assertEqual(uhd._color(Path(tmp), 38, "cpu")[1]["device"], "cpu")
            self.assertEqual(masks[-1], "31")

    def test_full_grid_color_copy(self):
        uhd = adaptive.uhd
        def emit(work, engine, command, *args, options=None):
            if command == "enc-fine-d3d12":
                self.assertEqual(args[3:5], (1, 1))
                self.assertEqual(int(options["INK_X_MASK"]) & 0xe000, 0xe000)
                self.assertEqual(options["INK_FIELD_MASK"], "31")
                self.assertEqual(options["INK_X_EDGE_RD"], "192")
            if command == "compact-header":
                (work / "short").write_bytes(b"ICRE" + bytes(20))
            if command == "color-mix":
                self.assertEqual((work / "short").read_bytes()[:4], b"ICRH")
                (work / "mixed").write_bytes(b"ICRP" + bytes(18))
        with TemporaryDirectory() as tmp, patch.object(uhd, "_run", emit):
            self.assertEqual(uhd._ibc(Path(tmp), 64, "d3d12")[0], b"ICRP" + bytes(18))

    def test_fine_r5_keeps_copy_tools_and_screen_phase(self):
        uhd = adaptive.uhd
        def emit(work, engine, command, *args, options, stdin):
            self.assertEqual(int(options["INK_X_MASK"]) & 0xe000, 0xe000)
            self.assertEqual(options["INK_P2_ENTROPY"], "1")
            self.assertNotIn("INK_P2_FAST", options)
            (work / "packet").write_bytes(b"ICRT" + bytes(20))
            return b'{"period":1}' if screen else b'{}'

        with TemporaryDirectory() as tmp, patch.object(uhd, "_run", emit):
            for screen, q, magic in ((False, 9, b"IPR5"), (False, 8, b"ICRT"), (True, 90, b"ICRT")):
                pkt, _ = uhd._pipe(Path(tmp), q, "fine-r5", "cpu")
                self.assertEqual(pkt[:4], magic)
        self.assertEqual(int(uhd._pipe_options("preset2")["INK_X_MASK"]) & 0xe000, 0)

    def test_p1_r5_bypasses_native_finish(self):
        uhd = adaptive.uhd
        def run(work, name, command, *args):
            data = (work / args[-2]).read_bytes()
            if command == "dec":
                self.assertEqual((name, data), ("ties" if prefix else "pipe", prefix + raw + b"body"))
                (work / args[-1]).write_bytes(b"\x01\0")
            else:
                self.assertEqual((name, command, data), ("pipe", "finish-r5", b"\x02\0"))
                (work / args[-1]).write_bytes(b"\x03\0")

        with patch.object(uhd, "FRAME", 2), patch.object(uhd, "_run", run):
            for prefix in (b"IMH3", b""):
                for tag, raw in ((b"ICRH", b"ICRE"), (b"ICRP", b"ICRM")):
                    packet = b"IRP5" + (49).to_bytes(2, "little") + prefix + tag + b"body"
                    with patch("uhd.r5.restore", return_value=b"\x02\0") as restore:
                        self.assertEqual(uhd.decode(packet, cpu=True), b"\x03\0")
                        restore.assert_called_once_with(b"\x01\0", 49, True, None)
        for q in (0, 8, 513):
            with self.assertRaises(ValueError):
                uhd.decode(b"IRP5"+q.to_bytes(2, "little")+b"ICRH", cpu=True)

    def test_pure_uses_regional_search(self):
        uhd = adaptive.uhd
        with TemporaryDirectory() as tmp, patch.object(uhd, "_ties", return_value=(b"", {})) as ties:
            src = Path(tmp) / "frame"
            with src.open("wb") as fp:
                fp.truncate(uhd.FRAME)
            for preset in ("p1-ties", "p1-pure", "p1-direct"):
                uhd.encode(src, 49, preset, "d3d12")
                self.assertEqual(ties.call_args.kwargs["pure"], preset == "p1-pure")
                self.assertEqual(ties.call_args.kwargs["direct"], preset == "p1-direct")
                uhd.encode(src, 49, "p1-chroma", "d3d12")
                self.assertTrue(ties.call_args.kwargs["pure"] and ties.call_args.kwargs["sparse_chroma"])

    def test_dark_offsets_keep_fixed_bins(self):
        uhd = adaptive.uhd
        rec = np.full(adaptive.N*3//2, 512, "<i2")
        rec[0] = rec[32] = rec[adaptive.N-1] = 120
        src = rec.copy()
        src[0], src[32], src[adaptive.N-1] = 117, 123, 112
        src[adaptive.N:] += 2
        table = uhd.bias.fit(src, rec)
        self.assertTrue(np.array_equal(uhd.bias.apply(rec, table), src))
        rec[0] = src[0] = 128
        self.assertTrue(np.array_equal(uhd.bias.apply(rec, table), src))
        for damaged in (table[:-1], table + b"!", bytes(20)):
            with self.assertRaises(ValueError):
                uhd.bias.apply(rec, damaged)
        with self.assertRaises(ValueError):
            uhd.decode(b"IDB1" + bytes(4) + b"IDB1" + bytes(4))

    def test_selection_without_worker(self):
        with patch.object(texture, "worker", return_value=Path("missing.exe")):
            for tag, sig in enumerate((b"IPJ1", b"ICRJ", b"IPJ3", b"IPJ3")):
                raw = sig + bytes(range(32))
                packet = adaptive.wrap(tag, raw)
                kind, out, turn = adaptive.unwrap(packet)
                self.assertEqual((out, len(packet)), (raw, len(raw)+1))
                self.assertEqual(kind == "traditional", tag == 1)
                self.assertEqual(bool(turn), tag >= 2)
        for bad in (b"", bytes([7])*32, bytes([32])*32, bytes(40)):
            with self.assertRaises(ValueError):
                adaptive.unwrap(bad)


if __name__ == "__main__":
    unittest.main()
