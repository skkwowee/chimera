"""Match shrinkage and outcome orientation across spacing and access baselines."""

import numpy as np
from crocoiteeuclasekeelclock16 import data, designs, folds, loom, predict, read, store
from crocoiteeuclaseloomvalue16 import team


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    p = read("pair", loom)
    m = read("probe", loom)
    v = read("value", loom)
    a = read("access", store)
    gap = dict(team(z, p, m, n))["gap"]
    opts = dict(designs(a, z))
    i = z["i"]
    y = b["win"][src[i]]
    sign = np.where(z["h"] < 5, 1, -1)
    # The gap design is expressed in victim coordinates. Switch the output back to T.
    out = {}
    for name, x in dict(
        gap=gap,
        absolute=gap,
        base=opts["base"],
        route=opts["route"],
        core=opts["core"],
        holder=opts["holder"],
        joined=np.c_[opts["route"], gap[:, 11:]],
    ).items():
        for k, tr, te in folds(b, src):
            for pen in [1, 3, 8, 35, 70]:
                pred = predict(x, v["win"] if name == "gap" else y, tr[:, i], te[i], pen)
                if name == "gap" and pen == 70:
                    np.testing.assert_allclose(pred, v[k + "gapwin"])
                out[k + name + str(pen)] = np.where(sign == 1, pred, 1 - pred) if name == "gap" else pred
        print(name)
    np.savez(store("control"), **out)


if __name__ == "__main__":
    main()
