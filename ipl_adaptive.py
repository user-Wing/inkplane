"""UHD I1. Use decoded errors to compare whole packets at the requested CRF."""
import numpy as np

import fusion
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


def wrap(tag, packet):
    # 0 IPJ, 1 traditional, 2/3 IPJ with positive/negative chroma rotation.
    # 4 IPJ with phase-dependent correction.
    # Move the IPJ checksum in front so the final ICRJ remains self-delimiting.
    if tag != 1:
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
    if data[:4] != b"IPJ3" and (tag or data[:4] != b"IPJ1"):
        raise ValueError("Invalid I1 neural packet")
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

    def whole(name):
        # Every whole-frame candidate sits at its own calibrated CRF point.
        return wrap(1, detail(raw, q if quantize is None else quantize(name), name))

    best = reference = None
    # The slow P1 family keeps the full traditional tool set: it is asked first and
    # sets the quality bar; the neural chain is only the last resort.
    for name in WHOLE:
        traditional = whole(name)
        if reference is None:
            best, reference = traditional, score(decode(unwrap(traditional)[1]))
        elif len(traditional) < len(best) and not warning(score(decode(unwrap(traditional)[1])), reference):
            best = traditional
    traditional = whole("preset2")
    if len(traditional) < len(best) and not warning(score(decode(unwrap(traditional)[1])), reference):
        best = traditional
    anchor = best
    for step in (fusion.I2_STEP, 95 if q < 50 else 215):
        fusion.encode(session, raw, output, work, W, H, q, True, False, detail,
                      dynamic=dynamic, i2=True, neural_step=step)
        _, _, net, side, residual = fusion.unpack(output)
        base = np.fromfile(work/"filtered.yuv", "<i2")
        fused = wrap(0, output.read_bytes())
        if len(fused) < len(best):
            errors = score((base + decode(residual) - 512).clip(0, 1023))
            if not warning(errors, reference):
                best = fused
        fusion.pack(output, W, H, net, side)
        pure = wrap(0, output.read_bytes())
        if len(pure) < len(best) and not warning(score(base), reference):
            best = pure
        if step == fusion.I2_STEP and simple and best is anchor:
            break
        if len(pure) >= len(best):
            continue
        path = work/"diff.yuv"
        if step == fusion.I2_STEP and len(residual) > max(20000, len(net)//2) and q < 512:
            body = detail(path, min(512, q + max(1, q//24)))
            fusion.pack(output, W, H, net, side, body, uhd_detail=True)
            trial = wrap(0, output.read_bytes())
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
        joint = wrap(2 if sign > 0 else 3, output.read_bytes())
        if len(joint) < len(best):
            pred = decode(body, -sign)
            if not warning(score((base + pred - 512).clip(0, 1023)), reference):
                best = joint
    return best
