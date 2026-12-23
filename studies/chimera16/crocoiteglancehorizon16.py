"""Apply preplant elimination constraints to the predicted paths.
Train continuation odds only on nonterminal paths. The path labels
enter only training or scoring, never the prediction-time gate."""

import numpy as np
import omphacitecue16 as m
import pandas as pd
from crocoitebondscore16 import first, units
from crocoiteforkscore16 import OUT, context, decode, development, g, integrate, sample, score
from crocoiteglanceboard16 import FILE
from crocoiteglanceclock16 import FILE as OLD


def values(x, win, cv, path, t, c, margin, style):
    result = np.zeros_like(t, dtype=float)
    for train, test in zip(*cv, strict=True):
        i = np.flatnonzero(train)
        j = np.flatnonzero(test)
        if style != "ratio":
            i = i[(t[i, path[i]] > 0) & (c[i, path[i]] > 0)]
        design, transform = m.transform(x, i)
        gap = np.log((t.clip(0) + 0.5) / (c.clip(0) + 0.5))
        change = gap - gap[:, :1]
        cols = [4 * margin]
        if style != "linear":
            cols.extend([4 * change, 2 * (gap[:, 0, None] + np.zeros_like(gap))])
        delta = np.stack(cols, 2)
        fit = m.logistic(np.c_[design, delta[i, path[i]]], win[i], penalty=120)
        n = design.shape[1]
        result[j] = m.expit((transform(x[j]) @ fit[:n])[:, None] + delta[j] @ fit[n:])
    return result


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(OLD) as old:
        s = f["s"]
        np.testing.assert_array_equal(s, old["s"])
        _, x, sign = context(z, d, 0, s)
        win = d.win.to_numpy()[z["r"][s]].astype(float)
        live = z["x"][s, 4, :, 5] > 0
        nt = live[:, :5].sum(1)[:, None]
        nc = live[:, 5:].sum(1)[:, None]
        own = np.array([0, 1, 0, 2, 1, 1, 0, 0])
        opp = np.array([0, 0, 1, 0, 1, 1, 2, 0])
        t = nt - np.where(sign[:, None] < 0, own, opp)
        c = nc - np.where(sign[:, None] < 0, opp, own)
        margin = t - c - (nt - nc)
        i = np.arange(len(s))
        illegal = (t < 0) | (c < 0) | ((t == 0) & (c == 0))
        illegal[:, 4] |= np.where(sign < 0, nt[:, 0], nc[:, 0]) == 1
        illegal[:, 5] |= np.where(sign < 0, nc[:, 0], nt[:, 0]) == 1
        ids, r = np.unique(z["r"][s], return_inverse=True)
        init = np.zeros(len(s), bool)
        init[first(r, z["t"][s], s >= 0, s * 0)] = True
        thin = np.minimum(nt, nc).ravel()
        plan = units(
            dict(r=ids), r, dict(all=s >= 0, first=init, last=thin == 1, two=thin == 2, deep=thin >= 3, late=thin <= 2)
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            val = {}
            for h in ("256", "128", "512"):
                b, prefix = (f, "") if h == "256" else (old, h + "_")
                path = b[prefix + "path"]
                assert not illegal[i, path].any()
                direct, table = integrate(x, win, cv, 5 + margin[i, path], 11)
                base = table[i[:, None], 5 + margin]
                cont = values(x, win, cv, path, t, c, margin, "continuation")
                cont = np.where(t <= 0, 0.0, np.where(c <= 0, 1.0, cont))
                val["direct"] = direct
                for mode in ("both", "base"):
                    prob = decode(b[prefix + split + "_" + mode].astype(float))
                    clean = prob * (~illegal)
                    clean /= clean.sum(1, keepdims=True)
                    simple = (base * prob).sum(1)
                    late = (cont * clean).sum(1)
                    val[mode + h] = np.where(thin <= 2, late, simple)
                    if mode == "both":
                        val["plain" + h] = simple
                        val["end" + h] = late
                print(split, h, flush=True)
            val["mean"] = np.mean([val["both" + k] for k in ("128", "256", "512")], axis=0)
            costs = {k: np.c_[(v - win) ** 2, -np.log(np.where(win, v, 1 - v).clip(1e-8))] for k, v in val.items()}
            for ref in ("both256", "plain256"):
                score(rows, d, plan, split, ref, costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteglancehorizon.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
