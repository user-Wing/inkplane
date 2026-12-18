"""Feature-based color and rate settings for native 4K frames."""

COMMON = {
    "INK_LINE_Y": "-16", "INK_LINE_U": "-16", "INK_LINE_V": "-16",
    "INK_LINE_DZ": "90", "INK_LINE_CFL": "0", "INK_LINE_UV_Q": "100",
    "IPC1_STEP_CARRY": "0", "INK_LINE_UV_TRELLIS": "0", "INK_LINE_FREQ": "100",
    "INK_X_MASK": "1225188913", "INK_X_REFINE": "1", "INK_X_FILTER_GRAD": "80",
    "INK_X_SEAM_GUIDE": "1", "INK_X_WIDE_RECT": "1", "INK_X_CROSS_CHROMA": "1",
    "INK_X_JOINT_CFL": "1",
}
# Encoder trials only. A decoder needs no tuning parameters.
COLOR_TUNES = {
    "grain": {"INK_X_REGIONAL": "1", "INK_LINE_UV_Q": "180"},
    "broad": {"INK_X_PART": "1"},
    "flat3": {"INK_X_PART": "1", "INK_X_REGIONAL": "1", "INK_LINE_UV_Q": "165"},
    "flat4": {"INK_X_PART": "1", "INK_X_AQ": "5", "INK_X_LAMBDA_UV": "68", "INK_LINE_UV_Q": "135"},
    "lowrd": {"INK_X_PART": "1", "INK_X_LAMBDA_Y": "32", "INK_X_EDGE_RD": "96", "INK_LINE_UV_Q": "155"},
    "reverse": {},
    "steady": {"INK_X_REGIONAL": "1", "INK_X_LAMBDA_UV": "68", "INK_LINE_UV_Q": "105"},
    "subtle": {"INK_X_LAMBDA_Y": "36", "INK_X_EDGE_RD": "64"},
    "scale": {"INK_X_MS_RD": "96", "INK_X_GRID_RD": "32"},
    "wide": {"INK_X_PART": "1", "INK_X_MS_RD": "160", "INK_LINE_UV_Q": "180"},
}


def color_policy(frame, width, height):
    """Sample a fixed grid of 10-bit YUV420. No encoder output or target Q is used."""
    samples = memoryview(frame).cast("H")
    pitch = (width + 1) // 2
    u = width * height
    v = u + pitch * ((height + 1) // 2)
    count = flat = edge = detail = grain = chroma = saturation = dark = 0
    for row in range(2, height - 2, 17):
        for col in range(2, width - 2, 17):
            p = row * width + col
            y = samples[p]
            l, r = samples[p - 1], samples[p + 1]
            a, b = samples[p - width], samples[p + width]
            contrast = max(abs(l-y), abs(r-y), abs(a-y), abs(b-y))
            i = row // 2 * pitch + col // 2
            count += 1
            flat += contrast <= 2
            edge += contrast >= 32
            detail += contrast >= 8
            grain += contrast < 16 and abs(4*y-l-r-a-b) >= 12
            chroma += max(abs(samples[u+i]-samples[u+i+1]), abs(samples[v+i]-samples[v+i+1])) >= 6
            saturation += abs(samples[u+i]-512) + abs(samples[v+i]-512)
            dark += y < 160

    # Prefer the unfiltered reconstruction on dark or noisy sources.
    if grain*100 >= 3*count and edge*200 < count:
        return "grain"
    if not count or grain*100 >= 3*count or dark*10 >= count:
        return "clean"
    if edge*200 < count and detail*20 >= count:
        return "angle"
    if saturation < 20*count and flat*5 >= 4*count:
        return "lowrd" if flat*20 >= 19*count else "flat4"
    if edge*400 < count or edge*100 >= 7*count:
        return "clean"
    if detail*10 >= count:
        if saturation >= 150*count:
            return "broad"
        return "scale" if chroma*20 >= count else "clean"
    if saturation >= 70*count and flat*4 >= 3*count:
        return "flat3"
    return "broad"
