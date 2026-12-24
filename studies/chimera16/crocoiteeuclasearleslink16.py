"""Merge compatible conditional shares from Nimes and Arles before applying window masses."""

import numpy as np
from crocoiteeuclasearlesfit16 import path, read, store
from crocoiteeuclaselyonlink16 import generate


def shares():
    z = read("fit", path)
    for name, x in read("seed", store).items():
        if not name.endswith("wrong50"):
            z[name[:-2]] = x
    return z


def scenarios(a, k, pack, z):
    stream = generate(a, k, pack)
    yield next(stream)
    _, q, p, rate = next(stream)
    yield "oxford", q, p, rate
    i = a["i"]
    mass = np.bincount(i, q)[i]
    later = np.bincount(i, p)[i]
    for key, x in z.items():
        if not key.startswith(k):
            continue
        yield key[len(k) :], (q + mass * x) / 2, (p + later * x) / 2, rate


def tests():
    return [
        ("diagonal", "main"),
        ("diagonal", "oxford"),
        ("lag", "main"),
        ("both", "diagonal"),
        ("both", "lag"),
        ("both", "wrong"),
        ("diagonal", "wrong"),
        ("main", "none"),
        ("both", "oxford"),
        ("main", "oxford"),
        ("both", "tartan"),
    ]
