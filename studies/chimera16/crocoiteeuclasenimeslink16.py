"""Factor participant changes into pair selection and direction without using actual timing."""

import numpy as np
from crocoiteeuclaselyonlink16 import generate, pairs


def options(a, k, pack, z):
    e, rev, *_ = pairs(a)
    i = a["i"]
    stream = generate(a, k, pack)
    yield next(stream)
    _, q, p, rate = next(stream)
    yield "oxford", q, p, rate

    def allocate(x, share):
        mass = np.bincount(i, x)
        new = share * mass[i]
        pair = (new[e] + new[rev]) / (x[e] + x[rev])
        ratio = np.empty_like(x)
        ratio[e] = ratio[rev] = pair
        return (x + new) / 2, x * (1 + ratio) / 2, (x + new / ratio) / 2

    for tag in ["main", "none", "wrong"]:
        share = z[k + tag + "50"]
        u, v, w = allocate(q, share)
        t, r, s = allocate(p, share)
        yield tag, u, t, rate
        if tag == "main":
            yield "pair", v, r, rate
            yield "side", w, s, rate
            yield "early", u, p, rate
            yield "late", q, t, rate
            yield "direct", 2 * u - q, 2 * t - p, rate
            yield "light", (q + u) / 2, (p + t) / 2, rate


def tests():
    return [(t, "oxford") for t in ["main", "none", "wrong", "pair", "side", "early", "late", "direct", "light"]] + [
        ("main", "none"),
        ("main", "wrong"),
        ("main", "tartan"),
        ("oxford", "tartan"),
    ]
