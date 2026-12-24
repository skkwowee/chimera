"""Adjust the signed side margin without changing event or unordered pair mass."""

import numpy as np
from crocoiteeuclaseoxfordpool16 import pairs, read, store, tar
from crocoiteeuclasetartanjoint16 import models
from crocoiteeuclasetartanlink16 import bank


def bundle():
    return bank(), read("wide", tar), read("control", tar), read("pool", store), read("margin", store)


def forecasts(a, k, pack):
    base, wide, control, _, _ = pack
    early = base[2][k + "focusearly"]
    late = dict(models(a, k, base, wide, control))["blend"]
    return early, late


def targets(a, k, pack, early, late):
    _, _, _, pool, margin = pack
    i = a["i"]
    sign = np.where(a["u"] < 5, 1, -1)
    total = np.bincount(i, early + late)
    old = np.bincount(i, (early + late) * sign)
    yield "tartan", old
    for name, p in pool.items():
        if not name.startswith(k):
            continue
        tag = name[len(k) :]
        pred = total * (2 * p - 1)
        yield tag, pred
        if tag in ["motion", "history", "cover", "cue", "wrong", "lag", "now", "sharp"]:
            yield "half" + tag, (old + pred) / 2
    for name, p in margin.items():
        if not name.startswith(k) or name.endswith(("early", "late")):
            continue
        tag = name[len(k) :]
        pred = np.clip(p, -total, total)
        yield "ridge" + tag, pred
        if tag in ["motion", "cover"]:
            yield "part" + tag, (old + pred) / 2


def tests():
    return [
        ("motion", "base"),
        ("motion", "now"),
        ("motion", "wrong"),
        ("motion", "lag"),
        ("motion", "back"),
        ("motion", "flat"),
        ("sharp", "motion"),
        ("history", "motion"),
        ("cover", "history"),
        ("cue", "cover"),
        ("cue", "fake"),
        ("cover", "tartan"),
        ("motion", "tartan"),
        ("halfcover", "tartan"),
        ("halfmotion", "tartan"),
        ("halfcover", "halfwrong"),
        ("halfcover", "halfnow"),
        ("halfcover", "halfhistory"),
        ("halfcue", "halfcover"),
        ("ridgecover", "tartan"),
        ("ridgemotion", "ridgewrong"),
        ("ridgemotion", "motion"),
        ("ridgecover", "cover"),
        ("partcover", "tartan"),
        ("ridgecoverstrong", "ridgecover"),
        ("ridgecoverweak", "ridgecover"),
    ]


def allocate(a, q, p, goal):
    # Move the same fraction of probability on every edge of the overrepresented side.
    e, rev, *_ = pairs(a)
    i = a["i"]
    j = i[e]
    pos = np.bincount(j, q[e] + p[e])
    neg = np.bincount(j, q[rev] + p[rev])
    shift = (goal - pos + neg) / 2
    gain = np.clip(shift / neg, 0, 1)
    loss = np.clip(-shift / pos, 0, 1)

    def redistribute(x):
        diff = x[rev] * gain[j] - x[e] * loss[j]
        out = np.empty_like(x)
        out[e] = x[e] + diff
        out[rev] = x[rev] - diff
        return out

    return redistribute(q), redistribute(p)
