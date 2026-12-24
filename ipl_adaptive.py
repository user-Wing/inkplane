"""UHD I1. Use decoded errors to compare whole packets at the requested CRF."""
import numpy as np

import fusion
import ipl_hyper
import ipl_texture
import ipl_phase
import uhd
from ipl_select import warning

W, H = fusion.W, fusion.H
N = W*H
WHOLE = ("p1-pure", "p1-color", "p1-ties")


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
    if data[:4] != b"IPJ3" and (tag or data[:4] not in (b"IPJ1", b"IPJ4")):
        raise ValueError("Invalid I1 neural packet")
    if data[12:16] == b"IZP1":
        end = 12 + int.from_bytes(data[8:12], "little")
        if end + (fusion.LOCAL_SIZE if data[:4] == b"IPJ4" else 468) + 4 > len(data):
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


def controls(source):
    y = source[:N].reshape(H, W)
    dx = np.abs(y[:, 1:] - y[:, :-1])
    edge = np.maximum(dx[:, :-1], dx[:, 1:])
    delta = 2*y[:, 1:-1] - y[:, :-2] - y[:, 2:]
    line, glint = edge > 80, delta > 144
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
        blocks = np.sqrt(square[:N].reshape(45, 48, 80, 48).mean((1, 3)))
        outer = square[:N].sum(dtype="d") - square[:N].reshape(H, W)[176:-176, 336:-336].sum(dtype="d")
        return dict(rmse_y=np.sqrt(square[:N].mean()), u=u, v=v, rim=np.sqrt(outer/(N-1808*3168)),
                    p99=np.percentile(blocks, 99), line=mae(line), glint=mae(glint), dark=mae(dark),
                    seam=seam.mean())
    return errors


def encode(session, raw, output, work, q, dynamic, detail, quantize=None):
    import ipl_local

    src = np.fromfile(raw, "<i2")
    score = controls(src)
    # Measure coherent fields before neural analysis, including common grid pitches.
    small = src[:N].reshape(H, W)[::4, ::4]
    diff = np.abs(np.diff(small)).mean()
    regular = any(np.abs(small[:, k:] - small[:, :-k]).mean() < .45*diff for k in (4, 8, 12, 16))
    simple = regular or diff < 4 or np.std(src[N::16]) < 9
    def decode(p, sign=0):
        raw = uhd.decode(p, cpu=session.requested == "cpu", devices=session.devices)
        return np.frombuffer(rotate(raw, sign) if sign else raw, "<i2")

    best = reference = None

    def consider(packet):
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
        return best is traditional

    # Keep the first decoded P1 as the fixed quality reference. P1 has no Vulkan backend.
    family = () if session.requested == "vulkan" else WHOLE
    for name in family:
        level = quantize(name) if quantize else q
        packet = detail(raw, level, name)
        if name == "p1-color":
            (work / "short").write_bytes(packet)
            uhd._run(work, "pipe", "color-mix", "short", "mixed")
            packet = min(packet, (work / "mixed").read_bytes(), key=len)
        consider(packet)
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
    consider(detail(raw, q, "preset2"))
    consider(detail(raw, q, "fine-r5"))
    anchor = best
    compact = None
    local = session.convert == fusion.convert and ipl_local.available()

    def admit_base(net):
        nonlocal compact
        packed = ipl_hyper.squeeze(net)
        compact = None if packed is net else packed
        # Even the smallest base carries the selector, header, filter and CRC.
        return 1 + 16 + len(packed) + (fusion.LOCAL_SIZE if local else 468) < len(best)

    for step in (fusion.I2_STEP, 95, 215):
        if step == 215 and (q < 50 or (simple and best is anchor)):
            break
        if not fusion.encode(session, raw, output, work, W, H, q, True, False, detail,
                             dynamic=dynamic, i2=True, neural_step=step, admit_base=admit_base):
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
            corrected = np.frombuffer(ipl_local.apply(yuv, params), "<i2")
            if not warning(score(corrected), reference):
                fusion.pack(output, W, H, net, params)
                best = wrap(0, output.read_bytes(), compact)
        if len(pure) >= len(best):
            continue
        path = work/"diff.yuv"
        if step == fusion.I2_STEP:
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
