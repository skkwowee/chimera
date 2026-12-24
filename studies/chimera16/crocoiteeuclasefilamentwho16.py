"""Score directed outcomes, including no qualifying death. Marginalize to shooter and victim."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", store)
    rows = []

    p = read("pair", store)
    i, u, v = p["i"], p["u"], p["v"]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    state = f["state"]
    hit = state > 0

    def score(prob, none):
        rem = (none - ~hit) ** 2
        joint = np.add.reduceat((prob - p["y"]) ** 2, first) + rem

        def marginal(j):
            err = np.bincount(i * 10 + j, weights=prob - p["y"], minlength=len(r) * 10).reshape(-1, 10)
            return (err**2).sum(1) + rem

        return np.c_[joint, marginal(u), marginal(v)]

    for k, _, _ in forecasts(b, src):
        mass = f[k + "nowmass"]
        values = {}
        for tag in ["space", "motion", "now", "old", "fixed", "moved", "wrong", "sound", "other", "help", "fake"]:
            q = p[k + tag] * mass[i, 1 + (u >= 5).astype(int)]
            np.testing.assert_allclose(np.add.reduceat(q, first) + mass[:, 0], 1)
            values[tag] = score(q, mass[:, 0])
        tests = [("now", tag) for tag in ["space", "motion", "old", "fixed", "moved", "wrong"]] + [
            ("help", "now"),
            ("help", "fake"),
            ("sound", "now"),
            ("sound", "other"),
        ]
        for scope, mask in [("all", r >= 0), ("choice", np.bincount(i) > 2), ("early", n["age"] < 640)]:
            compare(rows, d, r, mask, 0, scope, k[:-1], values, tests, ["pair", "actor", "victim"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentwho.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
