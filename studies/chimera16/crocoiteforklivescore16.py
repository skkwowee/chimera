"""Pair forecasts on exactly the same still-active boards at each clock."""

import numpy as np
import pandas as pd
from crocoiteforklive16 import FILE
from crocoiteforkscore16 import OUT, clocks, context, decode, development, first, g, integrate, sample, score


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        a = dict(f)
    s, h, path = a["s"], a["h"], a["path"]
    y = np.eye(8)[path]
    win = d.win.to_numpy()[z["r"][s]].astype(float)
    margin = np.array([0, 1, -1, 2, 0, 0, -2, 0])
    assert (s[a["idx"]] == s).all()
    for landmark in (0, 16, 32):
        ix = np.flatnonzero(h == landmark)
        u = s[ix]
        plan = clocks(z, u)
        _, pressure, sign = context(z, d, landmark, u)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {k[len(split) + 1 :]: decode(v[ix].astype(float)) for k, v in a.items() if k.startswith(split + "_")}
            if landmark == 0:
                for name in ("old", "oldslot", "oldboard"):
                    if name in pred:
                        assert np.isfinite(pred[name]).all()
            pred["frozen"] = decode(a[split + "_full"][a["idx"][ix]].astype(float))
            score(
                rows,
                d,
                plan,
                split,
                "path" + str(landmark),
                {
                    k: np.c_[((v - y[ix]) ** 2).sum(1), (v[:, 3:7].sum(1) - y[ix, 3:7].sum(1)) ** 2]
                    for k, v in pred.items()
                },
                ["sum", "two"],
                "full",
            )
            direct, table = integrate(pressure, win[ix], (tr[:, u], te[:, u]), 5 + sign * margin[path[ix]], 11)
            val = table[np.arange(len(ix))[:, None], (5 + sign[:, None] * margin).astype(int)]
            odds = {k: (val * v).sum(1) for k, v in pred.items()}
            odds["direct"] = direct
            score(
                rows,
                d,
                plan,
                split,
                "price" + str(landmark),
                {k: ((v - win[ix]) ** 2)[:, None] for k, v in odds.items()},
                ["win"],
                "full",
            )
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        v = decode(a[split + "_full"].astype(float))
        for label, cols in (("both", [3, 4, 5, 6]), ("sweep", [3, 6]), ("back", [4, 5])):
            key = v[:, cols].sum(1)
            for cut in (0.25, 0.35, 0.45, 0.55, 0.65):
                j = first(z["r"][s], z["t"][s] + h, key >= cut, key)
                if not len(j):
                    continue
                yes = j[np.isin(path[j], cols)]
                miss = j[~np.isin(path[j], cols)]
                rows.append(
                    dict(
                        panel="call",
                        scope="all",
                        split=split,
                        design=label,
                        cut=cut,
                        n=len(j),
                        possible=len(np.unique(z["r"][s])),
                        hits=len(yes),
                        forecast=key[j].mean(),
                        update=(h[j] > 0).sum(),
                        quiet=(path[j] == 0).sum(),
                        lead=np.median(a["nxt"][yes]) if len(yes) else np.nan,
                        early=(a["lag"][yes] >= 16).sum(),
                        exact=a["exact"][yes].sum(),
                        repeat=a["repeat"][yes].sum(),
                    )
                )
                if split == "strict" and cut == 0.35 and label != "both":
                    for group in (
                        yes[(h[yes] > 0) & (a["lag"][yes] >= 16)],
                        miss[path[miss] > 0],
                        miss[path[miss] == 0],
                    ):
                        for k in group[:1]:
                            t = s[k]
                            print(
                                label,
                                d.iloc[z["r"][t]][["demo", "round"]].tolist(),
                                z["t"][t] + h[k],
                                h[k],
                                z["w"][t],
                                z["p"][t],
                                key[k],
                                path[k],
                                a["lag"][k],
                                a["nxt"][k],
                                a["exact"][k],
                                a["repeat"][k],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteforklivescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
