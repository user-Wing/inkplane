"""UHD I1. Use decoded errors to compare whole packets at the requested CRF."""
import numpy as np

import fusion
import ipl_content
import ipl_hyper
import ipl_texture
import ipl_phase
import uhd
from ipl_select import warning

W, H = fusion.W, fusion.H
N = W*H


def tools(span, edge, detail, lines, regular):
    """Keep color fields on every tile and shortlist extra tools from 10-bit samples."""
    smooth = lines <= .003 or span < 512
    grain = edge > 0 and detail > .5*edge and lines < .01
    modes = ["p1-color"]
    if regular or grain or (detail <= 2.5 and lines < .02):
        modes.append("p1-pure")
    if regular or grain or lines < .001:
        modes.append("p1-ties")
    if regular or smooth or grain:
        modes.extend(("fine-template", "edge-template"))
    return modes


def line_contrast(y):
    """Measure steps and narrow strokes against both flanks in 10-bit samples."""
    a = np.pad(y, 2, mode="edge")
    def contrast(left, right):
        return np.maximum(np.abs(left-right), np.minimum(np.abs(y-left), np.abs(y-right)))
    return np.maximum(contrast(a[2:-2, :-4], a[2:-2, 4:]), contrast(a[:-4, 2:-2], a[4:, 2:-2]))


def shortlist(y, uv=(), content=None):
    if content and content["diffuse"]:
        return ["p1-color"]
    p = y[3::8, 3::8]
    dx = y[3::8, 4::8] - p
    dy = y[4::8, 3::8] - p
    edge = np.abs(dx) + np.abs(dy)
    detail = np.abs(y[4::8, 4::8] - p - dx - dy)
    def repeats(a):
        base = np.abs(np.diff(a)).mean()
        return base >= 1 and any(np.abs(a[:, k:] - a[:, :-k]).mean() < .45*base for k in (2, 4, 6, 8))
    modes = tools(np.ptp(p), edge.mean(), detail.mean(), (edge > 80).mean(), repeats(p) or repeats(p.T))
    strong = line_contrast(y)[3::8, 3::8] > 80
    for plane in uv:
        strong |= line_contrast(plane)[1::4, 1::4] > 80
    # Sparse contours around smooth regions do not justify pruning regional AQ.
    density = strong.mean()
    if "p1-pure" not in modes and (density < .05 or detail.mean() <= 4 or
                                   (content and any(content[k] for k in ("texture", "diffuse", "shadow", "sparse_color")))):
        modes.append("p1-pure")
    if content:
        # Check actual repeated, non-uniform patches instead of treating any edge as a copy.
        tiles = y.reshape(y.shape[0]//8, 8, y.shape[1]//8, 8).transpose(0, 2, 1, 3)
        patches = tiles[np.ptp(tiles, axis=(2, 3)) > 80]
        seen = set()
        for block in patches:
            key = block.tobytes()
            if key in seen:
                modes.append("p1-ibc")
                break
            seen.add(key)
    elif strong.any() or (np.ptp(p) >= 80 and detail.mean() < 2):
        modes.append("p1-ibc")
    return modes


def field_candidate(y, uv, content, fitted):
    """Carry fast field tools into the P2 competition without running P1."""
    modes = shortlist(y, uv, content)
    if content["diffuse"]:
        return fitted, "p2-smooth", {}
    variant = "p2-copy" if "p1-ibc" in modes else "p2-region"
    if "edge-template" in modes:
        variant += "-template"
    stats = {}
    if content["shadow"]:
        a = np.frombuffer(fitted, "<i2")
        fitted = ipl_content.shadow_field(a[:N].reshape(H, W), a[N:].reshape(2, H//2, W//2), line_contrast(y))
    if content["sparse_color"]:
        fitted, stats["three"] = ipl_content.sample_chroma(fitted)
    return fitted, variant, stats


def rotate(data, sign):
    # Rotate the two signed chroma residuals by +/-45 degrees, Q14.
    u, v = np.frombuffer(data, "<i2", offset=2*N).reshape(2, -1).astype("i4") - 512
    uv = np.stack((u+sign*v, v-sign*u))
    uv = (uv*11585 + 8192) // 16384 + 512
    return data[:2*N] + uv.clip(0, 1023).astype("<i2").tobytes()


def wrap(tag, packet, compact=None):
    # 0 IPJ, 1 traditional, 2/3 IPJ with positive/negative chroma rotation.
    # 4 IPJ with phase-dependent correction.
    # Move the IPJ checksum in front so the final ICRJ remains self-delimiting.
    if tag != 1:
        if compact is not None:
            # Keep the original IPJ CRC. Restore the length and N17R bytes before checking it.
            end = 12 + int.from_bytes(packet[8:12], "little")
            packet = packet[:8] + len(compact).to_bytes(4, "little") + compact + packet[end:]
        packet = packet[-4:] + packet[:-4]
    data = ipl_texture.choose(packet, thorough=len(packet) > 190000)
    return bytes([tag*8 + data[0]]) + data[1:]


def unwrap(packet):
    if len(packet) < 17 or packet[0] >= 40:
        raise ValueError("Invalid I1 envelope")
    tag = packet[0] >> 3
    data = ipl_texture.restore(bytes([packet[0] & 7])+packet[1:])
    if tag == 1:
        return "traditional", data, None
    if tag == 4:
        weights, data = data[:ipl_phase.SIZE], data[ipl_phase.SIZE:]
    data = data[4:] + data[:4]
    if data[:4] != b"IPJ3" and (tag or data[:4] not in (b"IPJ1", b"IPJ4", b"IPJ5")):
        raise ValueError("Invalid I1 neural packet")
    if data[12:16] == b"IZP1":
        end = 12 + int.from_bytes(data[8:12], "little")
        if end + (fusion.LOCAL_SIZE if data[:4] in (b"IPJ4", b"IPJ5") else 468) + 4 > len(data):
            raise ValueError("Truncated I1 neural packet")
        net = ipl_hyper.restore(data[12:end])
        data = data[:8] + len(net).to_bytes(4, "little") + net + data[end:]
    def restore_detail(path, pixels):
        base = np.fromfile(path, "<i2")
        if tag == 4:
            return ipl_phase.restore(base, np.frombuffer(pixels, "<i2") - 512, weights)
        diff = np.frombuffer(rotate(pixels, -1 if tag == 2 else 1), "<i2")
        return (base + diff - 512).clip(0, 1023).tobytes()
    return "fusion", data, restore_detail if tag else None


def line_mask(y):
    # Match the native 10-bit evaluation mask without requiring OpenCV.
    p = np.pad(y, 1, mode="edge")
    def extrema(op):
        rows = op(p[:, 1:-1], op(p[:, :-2], p[:, 2:]))
        return op(rows[1:-1], op(rows[:-2], rows[2:]))
    return extrema(np.maximum) - extrema(np.minimum) > 80


def controls(source, *, diffuse=False):
    y = source[:N].reshape(H, W)
    dx = np.abs(y[:, 1:] - y[:, :-1])
    edge = np.maximum(dx[:, :-1], dx[:, 1:])
    delta = 2*y[:, 1:-1] - y[:, :-2] - y[:, 2:]
    line, glint = line_mask(y), delta > 144
    strong = line & (line_contrast(y) >= 160)
    u0, v0 = source[N:].reshape(2, H//2, W//2)
    color = np.maximum(line_contrast(u0), line_contrast(v0)) >= 160
    count = max(1, int(strong.sum()) + 2*int(color.sum()))
    dark = (y[:, 1:-1] < 128) & (edge < 14)

    def errors(rec):
        diff = (source - rec).astype("f")
        e = diff[:N].reshape(H, W)
        abs_y = np.abs(e[:, 1:-1])
        def mae(mask):
            return float(abs_y[mask].mean()) if mask.any() else 0.
        seam = np.concatenate((np.abs(e[:, 480::480]-e[:, 479:-1:480]).ravel(),
                               np.abs(e[270::270]-e[269:-1:270]).ravel()))
        square = diff**2
        u, v = np.sqrt(square[N:].reshape(2, -1).mean(1))
        priority = np.abs(e[strong]).sum(dtype="d")
        if color.any():
            priority += np.abs(diff[N:].reshape(2, H//2, W//2)[:, color]).sum(dtype="d")
        blocks = np.sqrt(square[:N].reshape(45, 48, 80, 48).mean((1, 3)))
        outer = square[:N].sum(dtype="d") - square[:N].reshape(H, W)[176:-176, 336:-336].sum(dtype="d")
        return dict(rmse_y=np.sqrt(square[:N].mean()), u=u, v=v, rim=np.sqrt(outer/(N-1808*3168)),
                    p99=np.percentile(blocks, 99), line=float(np.abs(e[line]).mean(dtype="d")) if line.any() else 0.,
                    strong=priority/count,
                    glint=mae(glint), dark=mae(dark),
                    seam=seam.mean())
    return errors


def encode(session, raw, output, work, q, dynamic, detail, quantize=None):
    import ipl_local

    src = np.fromfile(raw, "<i2")
    y, uv = src[:N].reshape(H, W), src[N:].reshape(2, H//2, W//2)
    content = ipl_content.analyze(y, *uv)
    score = controls(src, diffuse=content["diffuse"])
    # Measure coherent fields before neural analysis, including common grid pitches.
    small = src[:N].reshape(H, W)[::4, ::4]
    diff = np.abs(np.diff(small)).mean()
    regular = any(np.abs(small[:, k:] - small[:, :-k]).mean() < .45*diff for k in (4, 8, 12, 16))
    simple = regular or diff < 4 or np.std(src[N::16]) < 9
    def decode(p, sign=0):
        raw = uhd.decode(p, cpu=session.requested == "cpu", devices=session.devices)
        return np.frombuffer(rotate(raw, sign) if sign else raw, "<i2")

    best = reference = None

    def consider(packet, *, retry_edge=False):
        nonlocal best, reference
        traditional = wrap(1, packet)
        if reference is None:
            best, reference = traditional, score(decode(packet))
        elif len(traditional) < len(best):
            rec = decode(packet)
            flags = warning(score(rec), reference)
            if flags and packet[:4] in (b"IPR5", b"IRP5") and {"dark", "u", "v"}.intersection(flags):
                table = uhd.bias.fit(src, rec)
                traditional = wrap(1, b"IDB1" + len(table).to_bytes(4, "little") + table + packet)
                if len(traditional) < len(best):
                    flags = warning(score(uhd.bias.apply(rec, table)), reference)
            if not flags:
                best = traditional
            elif retry_edge and q > 9:
                # Spend a little of the rate saving before dropping an edge predictor.
                return consider(detail(raw, q - max(1, q//24), "edge-template"))
        return best is traditional

    # Fit constant, linear and quadratic fields before even the P2 anchor invokes R5.
    color_q = quantize("p1-color") if quantize else q
    color = detail(raw, color_q, "p1-smooth" if content["diffuse"] else "p1-color")
    modes = shortlist(y, uv, content)
    ibc = detail(raw, color_q, "p1-ibc") if "p1-ibc" in modes else None
    fields = []
    if session.requested != "vulkan" and "p1-pure" in modes:
        field = work / "field.yuv"
        if content["shadow"]:
            field.write_bytes(ipl_content.shadow_field(y, uv, line_contrast(y)))
            fields.append(detail(field, color_q, "p1-pure"))
        if content["sparse_color"]:
            field.write_bytes(ipl_content.sample_chroma(src)[0])
            fields.append(detail(field, color_q, "p1-pure"))
            if content["edge_color"]:
                fields.append(detail(field, color_q, "p1-chroma"))
    if content["diffuse"]:
        standard_detail = detail
        def detail(path, level=q, name="preset2"):
            return standard_detail(path, level, "p2-smooth")
    consider(detail(raw, q, "preset2"))
    for packet in fields:
        consider(packet)
        if color_q > 8:
            consider(b"IRP5" + color_q.to_bytes(2, "little") + packet[60:])
    if not content["diffuse"]:
        consider(detail(raw, q, "fine-r5"))
    for name in modes:
        if name in ("fine-template", "edge-template"):
            consider(detail(raw, q, name), retry_edge=name == "edge-template")
            continue
        if name == "p1-ibc":
            level, packet = color_q, ibc
        elif name == "p1-color":
            level, packet = color_q, color
            (work / "short").write_bytes(packet)
            uhd._run(work, "pipe", "color-mix", "short", "mixed")
            packet = min(packet, (work / "mixed").read_bytes(), key=len)
        else:
            if session.requested == "vulkan":
                continue
            level = quantize(name) if quantize else q
            packet = detail(raw, level, name)
        accepted = consider(packet)
        if not accepted and name == "p1-ibc" and packet[:4] in (b"ICRH", b"ICRP"):
            # The same coded coefficients can retain grain without the finish-3 pass.
            consider(packet[:3]+bytes([packet[3]-3])+packet[4:])
        if level > 8:
            # The learned filter replaces the IER1 edge pass and runs before finish-3.
            body = packet[60:] if packet[:4] == b"IER1" else packet
            accepted = consider(b"IRP5" + level.to_bytes(2, "little") + body)
            if accepted and name == "p1-pure" and level < 512:
                # Spend some of the restoration gain on rate, keeping the original guard.
                coarser = min(512, level + level//8)
                body = detail(raw, coarser, name)[60:]
                consider(b"IRP5" + coarser.to_bytes(2, "little") + body)
            if name == "p1-ties" and body[:4] in (b"ILG8", b"ILF8"):
                # R5 can predict chroma directly. Avoid a duplicate trial when lift was skipped.
                direct = detail(raw, level, "p1-direct")[60:]
                consider(b"IRP5" + level.to_bytes(2, "little") + direct)
    anchor = best
    compact = None
    oversized = False
    local = session.convert == fusion.convert and ipl_local.available()

    def admit_base(net):
        nonlocal compact, oversized
        packed = ipl_hyper.squeeze(net)
        compact = None if packed is net else packed
        # Even the smallest base carries the selector, header, filter and CRC.
        fits = 1 + 16 + len(packed) + (fusion.LOCAL_SIZE if local else 468) < len(best)
        if step == fusion.I2_STEP and not sparse:
            oversized = not fits
        return fits

    for step, sparse in ((fusion.I2_STEP, False), (95, False), (150, True), (130, True),
                         (215, False), (250, False), (250, True)):
        if step == 130 and not content["texture"]:
            continue
        if sparse and not (dynamic and getattr(session, "sparse_z", False)):
            continue
        if step == 215 and not oversized and (q < 50 or (simple and best is anchor and not content["texture"])):
            break
        if step == 250 and not local:
            break
        if not fusion.encode(session, raw, output, work, W, H, q, True, False, detail,
                             dynamic=dynamic, i2=True, neural_step=step, admit_base=admit_base, sparse_z=sparse):
            continue
        _, _, net, side, residual = fusion.unpack(output)
        base = np.fromfile(work/"filtered.yuv", "<i2")
        fused = wrap(0, output.read_bytes(), compact)
        if len(fused) < len(best):
            errors = score((base + decode(residual) - 512).clip(0, 1023))
            if not warning(errors, reference):
                best = fused
        fusion.pack(output, W, H, net, side)
        pure = wrap(0, output.read_bytes(), compact)
        if len(pure) < len(best) and not warning(score(base), reference):
            best = pure
        if local and len(pure) - 468 + fusion.LOCAL_SIZE < len(best):
            yuv = (work/"neural.yuv").read_bytes()
            params = ipl_local.fit(src.tobytes(), yuv)
            pixels = ipl_local.apply(yuv, params)
            corrected = np.frombuffer(pixels, "<i2")
            failures = warning(score(corrected), reference)
            if not failures:
                fusion.pack(output, W, H, net, params)
                best = wrap(0, output.read_bytes(), compact)
            elif net[:4] == b"N17S" and len(pure) - 468 + fusion.LOCAL_SIZE + 1 < len(best):
                from uhd.r5 import restore_fused
                restored = restore_fused(pixels, session.devices)
                if restored is not None and not warning(score(np.frombuffer(restored, "<i2")), reference):
                    fusion.pack(output, W, H, net, params, fusion.FUSED)
                    best = wrap(0, output.read_bytes(), compact)
                    failures = []
            if not content["diffuse"] and {"line", "strong"}.intersection(failures) and len(pure)-468+fusion.LOCAL_SIZE < len(best):
                import ipl_contour
                pixels = corrected.tobytes()
                contour = ipl_contour.fit(pixels, src, line_mask(y))
                fusion.pack(output, W, H, net, params, contour)
                trial = wrap(0, output.read_bytes(), compact)
                if len(trial) < len(best):
                    restored = np.frombuffer(ipl_contour.apply(pixels, contour), "<i2")
                    if not warning(score(restored), reference):
                        best = trial
                        failures = []
            if failures and "u" not in failures and "v" not in failures:
                for step_size in ipl_local.GRIDS:
                    grid = ipl_local.fit_grid(src, corrected, step_size)
                    fusion.pack(output, W, H, net, params, grid)
                    trial = wrap(0, output.read_bytes(), compact)
                    if len(trial) < len(best):
                        pixels = ipl_local.apply_grid(corrected.tobytes(), grid)
                        if not warning(score(np.frombuffer(pixels, "<i2")), reference):
                            best = trial
                            break
        if len(pure) >= len(best):
            continue
        path = work/"diff.yuv"
        if step == fusion.I2_STEP and not content["diffuse"]:
            body = detail(path, q, "fine-r5")
            fusion.pack(output, W, H, net, side, body, uhd_detail=True)
            trial = wrap(0, output.read_bytes(), compact)
            if len(trial) < len(best):
                errors = score((base + decode(body) - 512).clip(0, 1023))
                if not warning(errors, reference):
                    best = trial
        if step == fusion.I2_STEP and len(residual) > max(20000, len(net)//2) and q < 512:
            body = detail(path, min(512, q + max(1, q//24)))
            fusion.pack(output, W, H, net, side, body, uhd_detail=True)
            trial = wrap(0, output.read_bytes(), compact)
            if len(trial) + ipl_phase.SIZE < len(best):
                pred = decode(body) - 512
                weights = ipl_phase.train(base, pred, src)
                corrected = ipl_phase.restore(base, pred, weights)
                if not warning(score(np.frombuffer(corrected, "<i2")), reference):
                    best = bytes([32 + trial[0]]) + weights + trial[1:]
        uv = np.fromfile(path, "<i2", offset=2*N).reshape(2, -1)[:, ::16].astype("f") - 512
        u, v = uv
        cov = np.mean(u*v)
        if abs(cov) <= .30*np.sqrt(np.mean(u*u)*np.mean(v*v)):
            continue
        sign = 1 if cov > 0 else -1
        path.write_bytes(rotate(path.read_bytes(), sign))
        body = detail(path)
        fusion.pack(output, W, H, net, side, body, uhd_detail=True)
        joint = wrap(2 if sign > 0 else 3, output.read_bytes(), compact)
        if len(joint) < len(best):
            pred = decode(body, -sign)
            if not warning(score((base + pred - 512).clip(0, 1023)), reference):
                best = joint
    return best
