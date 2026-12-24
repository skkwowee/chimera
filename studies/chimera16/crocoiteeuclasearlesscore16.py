"""Which part of the ordered forecast changed?"""

import numpy as np
import pandas as pd
from crocoiteeuclasearleslink16 import scenarios as options
from crocoiteeuclasearleslink16 import shares, tests
from crocoiteeuclaselyonlink16 import bank, folds, pairs
from crocoiteeuclasenimesfit16 import data, read, weave
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    pack = bank()
    a = read("data", weave)
    z = shares()
    e, rev, *_ = pairs(a)
    i = a["i"]
    hit = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    early = a["dt"][i] <= 32
    trade = a["reply"] <= 128
    sign = np.where(a["u"] < 5, 1.0, -1.0)

    def pool(x):
        return np.bincount(i, x)

    def slot(x, j):
        return (np.bincount(10 * i + j, x, minlength=10 * len(a["r"])).reshape(-1, 10) ** 2).sum(1)

    rows = []
    for k, _, _ in folds(b, src):
        vals = {}
        for name, q, p, rate in options(a, k, pack, z):
            if name == "oxford":
                baseline = (pool(q), pool(p))
            if name not in ["tartan", "oxford"]:
                np.testing.assert_allclose(pool(q), baseline[0], atol=1e-7)
                np.testing.assert_allclose(pool(p), baseline[1], atol=1e-7)
            x = q + p
            err = x - hit
            event = pool(err) ** 2
            match = event + pool(err**2)
            timing = event + pool((q - (hit & early)) ** 2 + (p - (hit & ~early)) ** 2)
            net = pool(sign * (x * (1 - rate) - (hit & ~trade[i]))) ** 2
            vals[name] = np.c_[
                match, timing, slot(err, a["u"]) + event, slot(err, a["v"]) + event, net, (pool(x * rate) - trade) ** 2
            ][: len(src)]
        for scope, mask in [("all", n["r"] >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(
                rows,
                d,
                n["r"],
                mask,
                0,
                scope,
                k[:-1],
                vals,
                tests(),
                ["order", "timed", "killer", "victim", "net", "trade"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearlesscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
