"""Wulfenite. Do better plant forecasts transfer to round estimates?
Restrict fitting and scoring of objectives to preplant clocks.
The archived tactical model was fit on the full development training
folds. Price its two-second counts with the existing all-clock fit.
"""

import numpy as np
import pandas as pd
from mimetitefocus16 import FILE as REF
from mimetitefocus16 import development, estimate, forms, g, law, load, m, read, roster
from seranditescore16 import e
from wulfenitenet16 import FILE, labels


def local(z, w):
    lag = labels(z, w, development()[0])
    ix = np.flatnonzero(lag > 0)
    return ix, lag[ix], {k: z[k][ix] for k in ("r", "t", "u", "win", "first")}


def subsets(b):
    return dict(
        all=np.arange(len(b["r"])), first=e.first_crossing(b, np.ones(len(b["r"])), 0), after=np.flatnonzero(b["first"])
    )


def baseline(z, w, bank, split, cv):
    core, _, _, a, b = roster(z)
    x = np.c_[core, forms(z, w, core)["only"][0]]
    i, j = np.indices((6, 6)).reshape(2, -1)
    mass = law(bank[split + "_none"], z) @ np.eye(11)[j - i + 5]
    win = (mass * estimate(z, cv, x, b - a)).sum(1)
    return np.where(z["u"] < 5, win, 1 - win)


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    w = load(z)
    ix, lag, b = local(z, w)
    meta = d.iloc[b["r"]].reset_index(drop=True)
    truth = np.c_[lag <= 320, lag <= 640, b["win"] == (b["u"] < 5)]
    rows = []
    with np.load(REF) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            scores = {}
            ref = baseline(z, w, f, split, cv)[ix]
            for key, p in arms.items():
                if not key.startswith(split + "_"):
                    continue
                v = np.c_[p[:, :3], p[:, 5], (ref + p[:, 5]) / 2]
                scores[key.split("_")[1]] = (v - truth[:, [0, 1, 2, 2, 2]]) ** 2
            print(split, {k: x.mean(0).round(7).tolist() for k, x in scores.items()}, flush=True)
            for scope, i in subsets(b).items():
                for a, c in [
                    ("base", "route"),
                    ("route", "full"),
                    ("wrong", "full"),
                    ("base", "full"),
                    ("line", "full"),
                    ("full", "motion"),
                ]:
                    if a in scores and c in scores:
                        g.summarize(
                            rows,
                            meta.iloc[i],
                            "brier",
                            split,
                            scope,
                            a + "_vs_" + c,
                            ["plant5", "plant10", "direct", "via", "blend"],
                            scores[a][i],
                            scores[c][i],
                        )
                for name in ("route", "full"):
                    v = scores[name]
                    old = ((ref - truth[:, 2]) ** 2)[:, None]
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "win",
                        split,
                        scope,
                        name,
                        ["direct_vs_via", "count_vs_via", "count_vs_blend"],
                        np.c_[v[:, 2], old, old][i],
                        v[i][:, [3, 3, 4]],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "wulfenitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
