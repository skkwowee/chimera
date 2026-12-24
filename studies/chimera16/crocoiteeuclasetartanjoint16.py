"""Use the same Sateen direction shares to test full-grid timing and pair allocation."""

import numpy as np
from crocoiteeuclasetartanlink16 import pairs, variants


def models(a, k, bundle, wide, control):
    race = bundle[2]
    early = race[k + "focusearly"]
    p = race[k + "focuslate"]
    i = a["i"]
    e, rev, *_ = pairs(a)
    idx = i[e]
    survival = 1 - np.bincount(i, early)
    mass = p[e] + p[rev]
    direction = p[e] / mass
    yield "race", p
    for tag, _, q in variants(a, k, bundle):
        if tag == "safe":
            safe = q
            yield "safe", safe
            break
    for key, q in {**wide, **control}.items():
        if not key.startswith(k):
            continue
        tag = key[len(k) :]
        joint = np.empty_like(p)
        joint[e] = survival[idx] * q * direction
        joint[rev] = survival[idx] * q * (1 - direction)
        assert np.bincount(i, joint + early).max() < 1 + 1e-8
        yield tag, joint
        if tag == "cover":
            yield "avg", (joint + p) / 2
            yield "blend", (joint + safe) / 2
            yield "timing", p * (np.bincount(i, joint) / np.bincount(i, p))[i]
            yield "shares", joint * (np.bincount(i, p) / np.bincount(i, joint))[i]


def tests():
    return [
        ("path", "current"),
        ("gatepath", "path"),
        ("gatepath", "gatelag"),
        ("gatepath", "gatewrong"),
        ("gatepath", "gatereverse"),
        ("history", "gatepath"),
        ("cover", "history"),
        ("cue", "history"),
        ("cue", "fake"),
        ("cover", "race"),
        ("avg", "race"),
        ("blend", "avg"),
        ("blend", "safe"),
        ("blend", "race"),
        ("timing", "race"),
        ("shares", "race"),
    ]
