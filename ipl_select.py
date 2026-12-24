"""Whole-frame quality limits and constant-mode rate comparison."""
import math


def warning(candidate, reference):
    issues = []
    for key in ("rmse_y", "u", "v", "rim", "line", "glint", "dark", "seam", "p99"):
        if key == "rim" and key not in reference:
            continue
        limit = .10 if key in ("rmse_y", "u", "v", "rim") else .50
        if key not in candidate or candidate[key] > reference[key] * 10**(limit/20) + 1e-9:
            issues.append(key)
    if "cambi" in reference and candidate.get("cambi", math.inf) > reference["cambi"] + .030000001:
        issues.append("cambi")
    return issues


def at93(pair):
    """Interpolate log bytes and errors in dB. Keep the upper real packet separate."""
    low, high = pair
    if (low["id"] != high["id"] or low["route"] != high["route"]
            or low.get("src") != high.get("src")):
        raise ValueError("Mixed source or recipe")
    a, b = low["v1"], high["v1"]
    if not (91 <= a <= 93 <= b <= 95 and 0 < low["file"] <= high["file"]):
        raise ValueError("Unbracketed or nonmonotone V1 pair")
    t = (93-a)/(b-a) if b > a else 0
    def log_value(key):
        return math.exp((1-t)*math.log(max(low[key], 1e-9)) + t*math.log(max(high[key], 1e-9)))
    result = {k: log_value(k) for k in ("file", "rmse_y", "u", "v", "rim", "line", "glint", "dark", "seam", "p99")
              if k in low and k in high}
    if "cambi" in low and "cambi" in high:
        result["cambi"] = (1-t)*low["cambi"] + t*high["cambi"]
    return result


def select93(reference, candidates):
    """The reference remains a valid option even if no candidate passes."""
    metric = at93(reference)
    best, upper, minimum = reference, reference[1], reference
    checks = {}
    for pair in candidates:
        if pair[0]["id"] != reference[0]["id"]:
            raise ValueError("Mismatched reference frame")
        price = at93(pair)
        upper_flags = warning(pair[1], reference[1])
        flags = warning(price, metric)
        checks[pair[1]["route"]] = (flags, upper_flags)
        if not upper_flags and pair[1]["file"] < upper["file"]:
            upper = pair[1]
        if not flags and not upper_flags and price["file"] < at93(best)["file"]:
            best = pair
        if price["file"] < at93(minimum)["file"]:
            minimum = pair
    return best, upper, minimum, checks
