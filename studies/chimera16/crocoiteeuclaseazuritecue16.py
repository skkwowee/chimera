"""Individual cue ablations, conditional on observed first link for diagnosis."""

import numpy as np
import pandas as pd
from crocoiteeuclaseazuriteproject16 import RAY
from crocoiteeuclaseazuritescore16 import DATA, OUT, SPLITS, load, score, units
from crocoiteeuclaselapisisolate16 import m
from crocoiteeuclasespheneangle16 import links


def main():
    b, z, d0, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(DATA) as obj:
        d = dict(obj)
    obs = d["obs"]
    valid = d["mask"][obs] & ~d["before"][obs] & d["ok"][:, None]
    n, j = np.where(valid)
    pair = obs[n]
    a, l = d["a"][pair], d["l"][pair]
    np.testing.assert_array_equal(a, n)
    y = d["future"][n, j].astype(float)
    hit = d["answer"][n, j].astype(float)
    with np.load(RAY) as f:
        rays = f["target"].reshape(-1, 50, 3)[a, links()[3][l, j]]
    x = np.c_[d["fixed"][pair, j], d["motion"][pair, j], rays].astype(float)
    cuts = units(dict(r=ids), r, dict(unseen=valid.any(1)))
    rows = []
    for split in SPLITS:
        val = {}
        for mode in ("neutral", "turn", "move", "react", "old", "steps", "fire", "hurt", "sight"):
            cue = np.zeros(len(n)) if mode == "neutral" else d[mode][pair, j]
            xx = np.c_[x, 3 * cue]
            pred = np.zeros((len(n), 2))
            for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                train = tr[n]
                test = te[n]
                for col, label in enumerate((y, hit)):
                    w = m.logistic(xx[train], label[train], penalty=6)
                    pred[test, col] = m.expit(xx[test] @ w)
            err = np.zeros((len(r), 2))
            np.add.at(err, n, (pred - np.c_[y, hit]) ** 2)
            val[mode] = err
        for ref in ("neutral", "turn"):
            score(rows, d0, cuts, split, "cue", val, ["open", "trade"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseazuritecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
