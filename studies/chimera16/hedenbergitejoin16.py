"""Hedenbergite. Can better firing clocks recover the right first source?

Use the held Clock distribution of first source and two deaths
conditional on discharge timing. Replace the six clock probabilities
with those from Strike, Tree or Countdown. Product keeps the revised
time probabilities and the original outcome law, removing dependence.
Within keeps both revised marginals. Retain all surviving slots.
Series intervals hold development predictions fixed.
"""

import numpy as np
import pandas as pd
from hedenbergitepair16 import FILE, FOE, truth
from hedenbergitescore16 import CHAIN, OUT, assess_one, development, models, problem, read
from hedenbergitescore16 import FILE as BASE
from hedenbergitetree16 import FILE as TREE


def shift(q, a):
    return q / q.sum(3, keepdims=True).clip(1e-25) * a[:, :, :, None]


def scores(q):
    p = q.sum(2)
    time = q.sum(3)
    return dict(
        joint=q.reshape(len(q), 10, -1),
        time=time,
        fast=time[:, :, :2].sum(2),
        retry=time[:, :, :5].sum(2),
        path=p,
        me=p[:, :, 2:6].sum(2),
        ally=p[:, :, 6:].sum(2),
        early_me=q[:, :, :2, 2:6].sum((2, 3)),
        alive_me=p[:, :, 2] + p[:, :, 4],
        win_duel=p[:, :, 4] + p[:, :, 8],
        death=p[:, :, 1::2].sum(2),
    )


def forecast(z, m, s):
    raw = models(FILE, z, m, s)
    old = raw["clock"].astype(float)
    clock = models(TREE, z, m, s)
    clock["countdown"] = models(BASE, z, m, s)["countdown"][:, :, :6]
    for k, a in clock.items():
        raw[k] = shift(old, a)
    q = raw["strike"]
    raw["within"] = q.sum(3, keepdims=True) * q.sum(2, keepdims=True)
    raw["product"] = q.sum(3, keepdims=True) * old.sum(2, keepdims=True)
    for p in raw.values():
        np.testing.assert_allclose(p.sum((2, 3)), 1, atol=2e-6)
    return raw


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    ref, _, masks = problem(z, m)
    cut = {k: v[m] for k, v in z.items()}
    # Label calculation uses only row-local fields and event times.
    y = truth(cut, ref + FOE, masks["live"])
    actual = scores(y)
    for tag in ("live", "miss", "rival", "single", "line", "hidden"):
        h = masks[tag]
        print(tag, h.sum(), {k: round(float(a[h].sum()), 2) for k, a in actual.items() if a.ndim == 2}, flush=True)
    rows = []
    for s in ("strict", "teams", "maps"):
        pred = {k: scores(v) for k, v in forecast(z, m, s).items()}
        chain = models(CHAIN, z, m, s)["chain"].sum(3)
        for tag in ("live", "miss", "rival", "single", "line", "hidden"):
            if s != "strict" and tag not in ("miss", "live"):
                continue
            i, j = np.where(masks[tag])
            here = dict(r=z["r"][m][i])
            frame = fr.iloc[i].reset_index(drop=True)
            for key, a in actual.items():
                if tag not in ("miss", "live") and key not in ("time", "fast", "joint", "path", "me"):
                    continue
                q = {k: v[key][i, j] for k, v in pred.items()}
                if key in ("time", "fast"):
                    q["chain"] = chain[i, j] if key == "time" else chain[i, j, :2].sum(1)
                if key not in ("joint", "early_me", "time", "fast", "retry"):
                    q.pop("within")
                    q.pop("product")
                assess_one(rows, here, frame, s, np.ones(len(i), bool), tag, key, a[i, j], q, "strike")
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "hedenbergitejoin.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
