"""Sequential calibration using only earlier completed rounds of the same demo."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import score, units
from crocoiteeuclasetalcnet16 import OUT, PANELS, SPLITS, cache, load, path
from scipy.special import expit, logit


def previous(d, ids):
    meta = d.iloc[ids]
    keys = meta.series.astype(str) + "/" + meta.demo
    game = pd.factorize(keys)[0]
    rnd = meta["round"].to_numpy()
    assert len(set(zip(game, rnd))) == len(ids)
    u, v = np.where((game[:, None] == game) & (rnd[:, None] > rnd))
    assert (rnd[u] > rnd[v]).all()
    return u, v


def history(edges, r, keep, hit, p):
    u, v = edges
    n = int(r.max()) + 1
    count = np.bincount(r[keep], minlength=n).clip(1)

    def total(x):
        val = np.bincount(r[keep], weights=x[keep], minlength=n) / count
        return np.bincount(u, weights=val[v], minlength=n)[r]

    # One regularized intercept step. Give each earlier round equal total weight.
    return total(hit - p) / (4 + total(p * (1 - p)))


def choices(l, e, r, keep, edges, y, role, slot):
    w = l.argmax(1) if role == "any" else slot
    i = np.arange(len(l))
    p = l[i, w].astype(float)
    immediate = e[i, w]
    hit = y[i, w]
    z = logit(p.clip(1e-7, 1 - 1e-7))
    offset = history(edges, r, keep, hit, p)
    return (
        w,
        hit,
        dict(
            raw=p,
            online=expit(z + offset),
            fixed=expit(z - 0.2),
            hybrid=expit(z - 0.2 + offset),
            low=expit(z - 0.4),
            urgency=expit(z - 0.75 * immediate),
        ),
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    edges = previous(d, ids)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(cache("forecast")) as f:
        for split in SPLITS:
            fold = b[split + "_te"].argmax(0)
            groups_by_round = fold[np.unique(r, return_index=True)[1]]
            assert np.array_equal(groups_by_round[edges[0]], groups_by_round[edges[1]])
            for h, m in PANELS:
                keep = a[str(h) + "_valid"]
                y = a["y"] & ((a["lag"] - h) >= m)[:, None]
                e, l = f[f"{split}_{h}_{m}_dosemotion"].transpose(1, 0, 2)
                for role in ("any", "return"):
                    w, hit, choiceset = choices(l, e, r, keep, edges, y, role, a["killer"])
                    groups = units(dict(r=ids), r, dict(all=keep, above=keep & (choiceset["raw"] >= 0.25)))
                    vals = {name: np.c_[(p - hit) ** 2, p, p - hit] for name, p in choiceset.items()}
                    score(rows, d, groups, split, f"{role}_{h}_{m}", vals, ["brier", "forecast", "bias"], "raw")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalccal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
