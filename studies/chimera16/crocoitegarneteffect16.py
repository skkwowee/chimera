"""Evaluate crossfire features on matched loss and win endpoints."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitegarnetisolate16 import FILE
from crocoitegarnetprice16 import BITS, MASK, build, g, m, objective, terms


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    rows = []
    with np.load(MASK) as b, np.load(FILE) as f:
        s = f["s"]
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
            losses = {}
            for mode in ("base", "full", "close", "team", "early", "peer"):
                law = f[key + mode].astype(float)
                law /= law.sum(1, keepdims=True)
                p = law @ BITS
                hit = law[np.arange(len(s)), truth]
                costs = np.c_[
                    1 - 2 * hit + (law**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    ((law @ margin - margin[truth]) ** 2).sum(1),
                    ((p - actual) ** 2).sum(1) / live.sum(1),
                    (law @ both - both[truth]) ** 2,
                ]
                law[(t == 0) & (c == 0)] = 0
                forecast = (table * law).sum(1) / law.sum(1)
                losses[mode] = np.c_[costs, (forecast - y) ** 2]
            for ref in ("full", "close"):
                score(rows, d, plan, split, "squad", losses, ["exact", "nll", "margin", "player", "both", "win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitegarneteffect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
