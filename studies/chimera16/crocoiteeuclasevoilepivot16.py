"""Distinguish who meets, who converts, and whether pair reassignment helps."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoileduel16 import loss
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    c = read("split", store)
    l, r = c["left"], c["right"]
    ix = g["ix"]
    rows = []
    names = ["aim", "hit", "kill"]
    tests = [("now", name) for name in ["rawnow", "motion", "old", "swap"]] + [
        ("rawnow", "rawmotion"),
        ("rawnow", "rawold"),
        ("help", "now"),
        ("damage", "now"),
        ("cue", "now"),
    ]
    for k, _, _ in folds(b, o["src"]):
        q = {key[len(k) :]: p for key, p in c.items() if key.startswith(k)}
        mass = z[k + "now"][l] + z[k + "now"][r]
        vals = {}
        for key, p in q.items():
            full = z[k + "now"].copy()
            full[l] = mass * p
            full[r] = mass * (1 - p)
            vals[key] = loss(g, full - z["y"])[:, 6:]
        compare(rows, d, o["r"][ix], o["core"][ix], 0, "marginal", k[:-1], vals, tests, names)
        i = ix[g["h"][l]]
        for j, name in enumerate(names):
            v = {key: ((p[:, j] - c["y"][:, j]) ** 2)[:, None] for key, p in q.items()}
            compare(rows, d, o["r"][i], o["core"][i] & c["known"][:, j], 0, "given", k[:-1], v, tests, [name])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoilepivot.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
