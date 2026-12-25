"""Whole-frame quality limits and constant-mode rate comparison."""
import math


def v1_rate(points, target):
    """Price a single native 2160p recipe using its nearest monotone V1 bracket."""
    if target not in (93, 95):
        raise ValueError("Expected a V1 target of 93 or 95")
    points = list(points)
    if len({(p["id"], p.get("src"), p["route"]) for p in points}) > 1:
        raise ValueError("Mixed source or recipe")
    def key(p):
        return abs(p["v1"]-target), p["file"], p["line"] if p.get("line") is not None else math.inf
    lows = sorted((p for p in points if 91 <= p["v1"] <= target), key=key)
    highs = sorted((p for p in points if target <= p["v1"] <= 97), key=key)
    for a in lows:
        for b in highs:
            if not 0 < a["file"] <= b["file"]:
                continue
            if a["v1"] == target:
                return a["file"], a, a
            t = (target-a["v1"])/(b["v1"]-a["v1"])
            return a["file"] * (b["file"]/a["file"])**t, a, b
    return None


def select_v1(candidates, *, line_reference=None):
    """Compare equal-V1 prices, optionally guarding interpolated line MAE at 0.5 dB."""
    candidates = list(candidates)
    keys = {(p["id"], p["target"]) for p in candidates}
    if line_reference is not None:
        keys.add((line_reference["id"], line_reference["target"]))
        line = line_reference.get("line")
        if line in (None, "") or not math.isfinite(line) or line < 0:
            raise ValueError("Invalid line reference")
        limit = line * 10**(.5/20) + 1e-9
        candidates = [p for p in candidates if p.get("line") not in (None, "") and 0 <= p["line"] <= limit]
    if len(keys) > 1:
        raise ValueError("Mixed frame or target")
    def key(p):
        line = p.get("line")
        return round(p["bytes"], 6), math.inf if line in (None, "") else line, p["method"]
    return min(candidates, key=key, default=None)


def choose_v1(incumbent, curves, anchor):
    """Compare independent curves with a decoded P2 anchor and explain each exit."""
    target = incumbent["target"]
    candidates = []
    for points in curves:
        rate = v1_rate(points, target)
        if rate is None:
            continue
        size, a, b = rate
        if a["id"] != incumbent["id"] or a["src"] != incumbent["src"]:
            raise ValueError("Mixed input in V1 selection")
        t = 0 if a == b else (target-a["v1"])/(b["v1"]-a["v1"])
        candidates.append(dict(id=a["id"], target=target, method=a["route"], bytes=size,
                               line=a["line"]*(1-t)+b["line"]*t, lo=a, hi=b))
    p2 = next((c for c in candidates if c["method"] == anchor), None)
    ref = dict(incumbent, line=min(incumbent["line"], p2["line"])) if p2 else incumbent
    best = select_v1(candidates, line_reference=ref) if p2 else None
    if best is None or best["bytes"] >= incumbent["bytes"]:
        best = incumbent
    for c in candidates:
        ok = select_v1([c], line_reference=ref) is not None
        c["pass"] = bool(p2) and ok
        c["reason"] = ("pending-anchor" if not p2 else "line" if not ok else
                       "chosen" if c is best else "size" if c["bytes"] >= incumbent["bytes"] else "runner-up")
    return best, candidates, ref["line"] * 10**(.5/20)


def warning(candidate, reference):
    issues = []
    for key in ("rmse_y", "u", "v", "rim", "line", "strong", "glint", "dark", "seam", "p99"):
        if key in ("rim", "strong") and key not in reference:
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
