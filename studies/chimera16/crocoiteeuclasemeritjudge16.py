"""Score fixed-read gun starts and target choice separately and together."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import load, score, units
from crocoiteeuclasemeritfactor16 import OUT, SPLITS, store

TAGS = ("range", "axis", "wrong", "lag", "aim", "link")


def main():
    b, z, d, _ = load()
    with np.load(store("quiet")) as f:
        v = dict(f)
    row = v["q"][v["i"]]
    ids, r = np.unique(z["r"][b["s"][row]], return_inverse=True)
    y = v["order"]
    pick = y.sum(1) == 1
    multiple = v["mask"].sum(1) > 1
    rot = v["rot"]
    hit = v["time"] <= 32
    valid = ~hit | pick
    allreads = units(dict(r=ids), r, dict(all=r >= 0))
    assignment = units(dict(r=ids), r, dict(all=valid, rot=valid & rot & multiple))
    given = units(dict(r=ids), r, dict(multi=pick & multiple, rot=pick & multiple & rot, quick=pick & multiple & hit))
    rows = []
    print(len(ids), valid.sum(), (pick & multiple).sum(), (pick & multiple & rot).sum())
    with np.load(store("net")) as net:
        for split in SPLITS:
            vals, combo, identity = {}, {}, {}
            p = net[split + "_aim_hit"]
            for name in TAGS:
                k = split + "_" + name + "_"
                q = net[k + "target"]
                h = net[k + "hit"]
                s = net[k + "shot"]
                vals[name] = np.c_[(s - (v["shot"] <= 8)) ** 2, (h - hit) ** 2]

                def directed(a, q=q):
                    return ((a[:, None] * q - (y & hit[:, None])) ** 2).sum(1) + (a - hit) ** 2

                combo[name] = np.c_[directed(h), directed(p)]
                identity[name] = np.c_[
                    ((q - y) ** 2).sum(1), -np.log((q * y).sum(1).clip(1e-15)), ~y[np.arange(len(y)), q.argmax(1)]
                ]
            for ref in ("range", "aim"):
                score(rows, d, allreads, split, "starts", vals, ["shot", "damage"], ref)
                score(rows, d, assignment, split, "joint", combo, ["directed", "fixed"], ref)
                score(rows, d, given, split, "choice", identity, ["brier", "log", "error"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemeritjudge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
