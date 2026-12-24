"""Reallocate mass across the full set of competing duels and the null branch."""

import numpy as np
from crocoiteeuclasetartanfit16 import pairs, read, sat, store


def bank():
    return read("fit", store), read("conditional", store), read("focus", sat), read("open", sat)


def variants(a, k, bundle):
    o, cond, focus, binary = bundle
    i = a["i"]
    first = focus[k + "focusearly"]
    later = focus[k + "focuslate"]
    yield "race", first, later
    e, rev, *_ = pairs(a)
    h, reads, ix = o["h"], o["reads"], o["ix"]
    e, rev = e[ix], rev[ix]
    idx = reads[h]
    np.testing.assert_array_equal(idx, i[e])
    size = len(a["r"])
    base = later[e] + later[rev]
    side = later[e] / base
    total = np.bincount(idx, base, minlength=size)
    survival = 1 - np.bincount(i, first)
    for label, tag in [
        ("base", "base"),
        ("prior", "prior"),
        ("cover", "cover"),
        ("rotated", "rotated"),
        ("pressure", "pressure"),
        ("wrong", "wrong"),
        ("lag", "lag"),
        ("reverse", "reverse"),
        ("team", "team"),
        ("context", "context"),
        ("binary", "cover"),
        ("unit", "cover"),
        ("fixed", "cover"),
        ("mass", "cover"),
        ("shares", "cover"),
        ("safe", "cover"),
        ("safeprior", "prior"),
        ("safepressure", "pressure"),
        ("safewrong", "wrong"),
        ("safelag", "lag"),
        ("safecontext", "context"),
    ]:
        q = o[k + tag]
        budget = np.ones(size)
        if label.startswith("safe"):
            budget = survival
            q = cond[k + tag] * survival[idx]
        if label == "binary":
            raw = binary[k + tag]
            q = raw / np.maximum(1, np.bincount(h, raw)[h])
        if label == "fixed":
            budget = survival
            q = q * np.minimum(1, budget[idx] / np.bincount(h, q)[h])
        if label == "shares":
            q = q * total[idx] / np.bincount(h, q)[h]
        if label == "mass":
            q = base * np.bincount(h, q)[h] / total[idx]
        p = q if label == "unit" else (base + q) / 2
        scale = (budget - np.bincount(idx, p, minlength=size)) / (budget - total)
        early = first if label.startswith("safe") or label == "fixed" else first * scale[i]
        late = later * scale[i]
        late[e] = p * side
        late[rev] = p * (1 - side)
        assert early.min() >= 0 and late.min() >= 0
        assert np.bincount(i, early + late).max() <= 1 + 1e-10
        yield label, early, late


def contrasts():
    return [
        ("cover", "race"),
        ("prior", "race"),
        ("cover", "prior"),
        ("cover", "rotated"),
        ("cover", "binary"),
        ("unit", "cover"),
        ("mass", "race"),
        ("shares", "race"),
        ("fixed", "cover"),
        ("safe", "cover"),
        ("safe", "race"),
        ("pressure", "cover"),
        ("pressure", "wrong"),
        ("pressure", "lag"),
        ("pressure", "team"),
        ("pressure", "reverse"),
        ("context", "pressure"),
        ("safepressure", "safe"),
        ("safepressure", "safewrong"),
        ("safepressure", "safelag"),
        ("safecontext", "safepressure"),
    ]
