"""Restore scheduled development folds from the original demo universe without volatile training caches."""

import numpy as np
from crocoiteeuclasegarnetdata16 import development, g
from crocoiteeuclasespooldata16 import weave
from crocoiteeuclasewarpsample16 import read, relay
from crocoitefeedray16 import FILE as RAY


def data():
    d = development()[0]
    with np.load(RAY) as f:
        rounds = f["r"]
    with np.load(weave("data")) as f:
        r, src = f["r"], f["src"]
        size = int(f["size"])
    n = read("grid", relay)
    roster = read("roster", relay)
    np.testing.assert_array_equal(n["r"], r[:size])
    b = {}
    ids = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = {demo: i for i, demo in enumerate(ids[rounds])}
    index = np.array([lookup[x] for x in ids[r]])
    for name, (tr, te) in g.clocks(d, dict(r=np.array([], int)), rounds):
        for suffix, m in [("tr", tr), ("te", te)]:
            bank = np.zeros((len(m), src.max() + 1), bool)
            bank[:, src] = m[:, index]
            np.testing.assert_array_equal(bank[:, src], m[:, index])
            b[name + "_" + suffix] = bank
    return b, d, src[:size], n, roster
