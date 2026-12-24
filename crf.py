"""Map the public CRF scale to the existing per-codec quantizers."""


def quantizer(preset: str, crf: int, space: str = "yuv") -> int:
    """CRF 36 approximates median VMAF v1 95 on native 4K animation."""
    if type(crf) is not int or not 1 <= crf <= 63:
        raise ValueError("CRF must be an integer in 1..63")

    if preset in ("preset2", "preset3", "preset4", "preset5", "preset6", "preset7", "i2"):
        preset = "p2"
    if preset == "p1":
        # Switch away from the residual layer before its quality overlaps
        # the expensive, low-step end of the neural-only quantizer range.
        if crf <= 14:
            return crf
        first, minimum, anchor = 15, 62, 76
    elif preset == "n17":
        first, minimum, anchor = 1, 25, 90 if space == "ipt" else 69
    elif space == "ipt" and preset in ("p1-gs", "p1-fast", "p2", "p2-tc", "p1-ties", "p1-color", "p1-pure", "p2-mix", "p2-pipe",
                                    "p2-fast", "p2-vote", "p2-fine"):
        first, minimum, anchor = 1, 1, 35
    elif preset.startswith("p1-"):
        first, minimum, anchor = 1, 1, 46
    elif preset == "p2" or preset.startswith("p2-"):
        first, minimum, anchor = 1, 1, 45
    else:
        raise ValueError("CRF requires a lossy preset")

    if crf <= 36:
        return round(minimum + (anchor - minimum) * (crf - first) / (36 - first))
    # The native SVT-derived scale grows about eightfold from 36 to 63.
    return round(anchor * 2 ** ((crf - 36) / 9))
