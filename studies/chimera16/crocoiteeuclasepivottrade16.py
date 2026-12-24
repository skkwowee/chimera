"""Forecast the reply to any possible opening gun casualty from preplant evidence."""

import numpy as np
from crocoiteeuclasenorthnet16 import SPLITS, panel
from crocoiteeuclaseorbitnet16 import predict
from crocoiteeuclasepivotevent16 import north, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("help")) as a, np.load(store("event")) as e, np.load(north("net")) as net:
        f = dict(a)
        i, j = f["i"], f["j"]
        ok = f["allowed"]
        y = e["tradeTick"][i] > 0
        real = (e["kill"][i] == j) & keep[i]
        assert not (real & y & ~ok).any()
        print((real & ok).sum(), (real & y).sum())
        out = {}
        for name, keys in dict(
            base=[],
            range=["ranges"],
            route=["ranges", "route"],
            hand=["ranges", "route", "hand"],
            wrong=["ranges", "route", "wrong"],
        ).items():
            x = np.concatenate([f[k] for k in ["base", *keys]], 2)
            for split in SPLITS:
                k = split + "_"
                te = b[k + "te"][:, q[i]].argmax(0)
                tr = b[k + "tr"][:, q[i]]
                w = net[k + "guard"][i, 2]
                p, _ = predict(x, y, real & ok, tr, te, site[i], np.c_[w, 1 - w], 140)
                value = np.zeros((len(q), 50))
                value[i, j] = p * ok
                out[k + name] = value
            print(name)
    np.savez(store("trade"), **out)


if __name__ == "__main__":
    main()
