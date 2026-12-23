"""Can ordered gun branches calibrate the distribution of roster changes?
Approximate grouping only. Extra deaths and non-gun deaths need not match."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitegarnetfocus16 import FILE
from crocoitegarnetprice16 import BITS, MASK, STEP, TABLE, build, g, get, m, objective, price, project, terms


def groups():
    t = BITS[:, :5].sum(1)
    c = BITS[:, 5:].sum(1)
    code = np.select([(t > 0) & (c > 0), t >= 2, c >= 2, t == 1, c == 1], [5, 3, 4, 1, 2], 0)
    return np.eye(6)[code]


def target(path, feed, illegal):
    clean = path * (~illegal)
    clean /= clean.sum(1, keepdims=True)
    t = feed < 5
    out = np.c_[
        clean[:, 0],
        np.where(t, clean[:, 1], clean[:, 2]),
        np.where(t, clean[:, 2], clean[:, 1]),
        np.where(t, clean[:, 3], clean[:, 6]),
        np.where(t, clean[:, 6], clean[:, 3]),
        clean[:, 4] + clean[:, 5],
    ]
    return out, clean[:, 7]


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    rows = []
    with np.load(MASK) as b, np.load(FILE) as f, np.load(STEP) as step, np.load(TABLE) as prior:
        s = f["s"]
        v = get(step, 32)
        np.testing.assert_array_equal(s, v["s"])
        np.testing.assert_array_equal(b["s"], s)
        ix = np.searchsorted(a["s"], s)
        np.testing.assert_array_equal(a["s"][ix], s)
        feed = np.c_[x["both"][ix], make("full")[ix]]
        y = a["win"][ix]
        actual = b["y"][:, :, 0]
        live = b["live"]
        obs, delta, t, c, _ = terms(z, s, live, actual)
        truth = (actual @ 2 ** np.arange(10)).astype(int)
        both = (BITS[:, :5].sum(1) > 0) & (BITS[:, 5:].sum(1) > 0)
        margin = np.eye(11)[5 + (BITS @ np.where(np.arange(10) < 5, -1, 1)).astype(int)]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        view = z["view"][s, 7]
        plan = units(
            dict(r=ids),
            r,
            dict(all=s >= 0, overlap=(view.sum(1) >= 2).any(1), clear=view.any((1, 2)), first=a["init"][ix]),
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            table = np.zeros_like(t)
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                i = np.flatnonzero(train)
                j = np.flatnonzero(test)
                xx, st = m.transform(feed, i)
                beta = m.logistic(np.c_[xx, obs[i]], y[i], penalty=120)
                logits = (st(feed[j]) @ beta[:-4])[:, None] + delta[j] @ beta[-4:]
                table[j] = np.where((t[j] > 0) & (c[j] > 0), m.expit(logits), (c[j] == 0).astype(float))
            path = project(v[key + "full"].astype(float), v["feed"])["path"]
            illegal = prior["illegal"][ix]
            pair = price(prior[split][ix], path, illegal)
            bucket = groups()
            law = f[key + "fresh"].astype(float)
            law[(t == 0) & (c == 0)] = 0
            law /= law.sum(1, keepdims=True)
            mass = law @ bucket
            goal, tie = target(path, v["feed"], illegal)
            goal += mass * tie[:, None]
            # If no legal casualty mask represents a path, preserve normalization.
            goal *= mass > 1e-14
            goal /= goal.sum(1, keepdims=True)
            revised = law * ((goal / mass.clip(1e-14)) @ bucket.T)
            np.testing.assert_allclose(revised @ bucket, goal, atol=1e-8)
            losses = {}
            odds = {"pair": pair}
            for mode, pred in (("raw", law), ("fused", revised), ("half", 0.5 * (law + revised))):
                p = pred @ BITS
                hit = pred[np.arange(len(s)), truth]
                losses[mode] = np.c_[
                    1 - 2 * hit + (pred**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    ((pred @ margin - margin[truth]) ** 2).sum(1),
                    ((p - actual) ** 2).sum(1) / live.sum(1),
                    (pred @ both - both[truth]) ** 2,
                ]
                odds[mode] = (pred * table).sum(1)
            odds["mix"] = (pair + odds["raw"]) / 2
            score(rows, d, plan, split, "squad", losses, ["exact", "nll", "margin", "player", "both"], "raw")
            costs = {k: np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-8))] for k, p in odds.items()}
            for ref in ("pair", "raw"):
                score(rows, d, plan, split, "price", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitegarnetfuse.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
