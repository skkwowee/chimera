"""Common opening mass with conditional direction and conditional firearm return."""

import numpy as np
from crocoiteeuclaselyonnet16 import data as data
from crocoiteeuclaselyonnet16 import folds as folds
from crocoiteeuclaselyonnet16 import pairs as pairs
from crocoiteeuclaselyonnet16 import (
    path,
    store,
)
from crocoiteeuclaselyonnet16 import read as read
from crocoiteeuclaselyonnet16 import weave as weave
from crocoiteeuclaseoxfordlink16 import bundle, forecasts
from crocoiteeuclasesateenjudge16 import replace
from crocoiteeuclasesateenprice16 import calico


def bank():
    return bundle(), read("help", calico), read("seed", store), read("net", path), read("team", path)


def generate(a, k, pack):
    fixed, help, old, net, team = pack
    early, late = forecasts(a, k, fixed)
    e, rev, *_ = pairs(a)
    rate = np.bincount(help["edge"], help[k + "motion"], minlength=len(a["i"]))
    yield "tartan", early, late, rate

    def mix(q, p):
        return (q + replace(q, e, rev, p)) / 2

    ox = old[k + "joint"]
    yield "oxford", mix(early, ox), mix(late, ox), rate
    for group in (net, team):
        for label, v in group.items():
            if not label.startswith(k):
                continue
            tag = label[len(k) :]
            one = mix(early, v[:, 0, 0])
            two = mix(late, v[:, 1, 0])
            if tag in ("base", "clock", "full"):
                yield tag, one, two, rate
                if tag == "clock":
                    yield "reverse", mix(early, v[:, 1, 0]), mix(late, v[:, 0, 0]), rate
                continue
            new = np.zeros_like(rate)
            new[e] = v[:, 0, 1]
            new[rev] = v[:, 0, 2]
            assert np.array_equal(v[:, 0, 1:], v[:, 1, 1:])
            yield tag, one, two, new
            if tag in ["joint", "ready", "signal"]:
                yield tag + "dir", one, two, rate
                yield tag + "ret", mix(early, ox), mix(late, ox), new
                yield tag + "half", one, two, (rate + new) / 2


def tests():
    return [
        ("oxford", "tartan"),
        ("base", "oxford"),
        ("clock", "base"),
        ("clock", "reverse"),
        ("full", "base"),
        ("reply", "base"),
        ("joint", "clock"),
        ("joint", "oxford"),
        ("jointdir", "oxford"),
        ("jointret", "oxford"),
        ("jointhalf", "oxford"),
        ("shape", "omit"),
        ("ready", "shape"),
        ("ready", "omit"),
        ("ready", "lag"),
        ("ready", "fake"),
        ("ready", "oxford"),
        ("readydir", "oxford"),
        ("readyret", "oxford"),
        ("readyhalf", "oxford"),
        ("signal", "ready"),
        ("signal", "swap"),
        ("signal", "oxford"),
        ("signalhalf", "oxford"),
    ]
