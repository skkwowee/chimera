"""Piedmontite. Do forecast actions convey information beyond casualties?

Fit per-age logistic winner prices on observed next counts and actions
in training. On held rounds integrate over predicted counts, plugging
in predicted side totals of fire, short damage, extended damage, a kill
with survival and a trade with survival. Check the identity component
using weights for relative proximity to the lead site and HP, rotating
predictions among live teammates. A second comparison adds current
readiness to both direct and count regressions. No future action enters
the held regression. Overlapping development series, spectator only.
"""

import numpy as np
import pandas as pd
from clinozoisitescore16 import OUT, bootstrap, common, development, load, prices, read, subset, transfer
from ilmeniteten16 import indices
from piedmontitenet16 import SPLITS, align, path
from tourmaliniteprice16 import team
from zoisitenet16 import path as previous


def represent(t, v):
    loc = t["access"][:, 2, :, 0, 0]
    hp = t["data"][:, :, 0] / 100
    scale = np.stack([hp, loc], 2)
    avg = np.zeros_like(scale)
    for m in team(t):
        avg += m[..., None] * (scale * m[..., None]).sum(1, keepdims=True) / m.sum(1)[:, None, None]
    # Same side totals under a permutation, only the projected weights change.
    return np.concatenate([v, ((scale - avg)[:, :, :, None] * v[:, :, None, :]).reshape(len(v), 10, -1)], 2)


def action(o, m):
    return np.stack([o[k][m] for k in ("shot", "fast", "hit", "kept", "trade")], 2)


def variants(t, o, g, m, s, pre):
    x = common(t)
    group = team(t)
    ability = np.concatenate([(pre * mask[..., None]).sum(1) for mask in group], 1)
    broad = np.c_[x, ability]
    direct, f = prices(t, s, x)
    now, fc = prices(t, s, broad)
    y = t["ten_y"][:, :, [3, 5, 6, 8, 10]].astype(float)
    marked = dict(t, go=represent(t, y))
    _, gross = prices(marked, s, x, tuple(range(5)))
    _, net = prices(marked, s, x, tuple(range(15)))
    v = action(o, m)
    flip = v[np.arange(len(y))[:, None], indices(t["ten_live"])]
    q = o["q"][m]
    b = g["q"][m]
    for u in group:
        np.testing.assert_allclose((u[..., None] * (flip - v)).sum(1), 0, atol=1e-7)
    a = represent(t, v)
    return dict(
        total=gross(q, a),
        weighted=net(q, a),
        rotate=net(q, represent(t, flip)),
        counts=f(q),
        direct=direct,
        now=now,
        broad=fc(q),
        head=o["direct"][m],
        old=gross(b, represent(t, action(g, m))),
        oldaction=gross(q, represent(t, action(g, m))),
        oldcounts=gross(b, a),
        oldplain=f(b),
    )


def main():
    z = transfer(load())
    info = align(z)
    h = info["loaded"]
    delay = info["wait"]
    pre = np.stack([h, h & (delay <= 8), h & (delay <= 32), h * np.exp(-delay / 32)], 2)
    d = development()[0]
    rows = []
    for age in (32, 0, 16):
        m = z["age"] == age
        t = subset(z, m)
        y = t["win"].astype(float)
        ix = np.lexsort((np.arange(len(y)), t["tick"], t["r"]))
        once = ix[np.r_[True, np.diff(t["r"][ix]) != 0]]
        for s in SPLITS:
            o = read(z, path(s, "budget"))
            g = read(z, previous(s, "ready"))
            est = variants(t, o, g, m, s, pre[m])
            for scope, j in dict(all=np.arange(len(y)), first=once).items():
                stat = bootstrap(d, t["r"][j])
                for name, refs in dict(
                    total=("counts", "old", "oldaction", "oldcounts", "direct", "head", "oldplain"),
                    weighted=("rotate", "total", "counts"),
                    broad=("now", "counts"),
                    counts=("direct", "head"),
                ).items():
                    a = est[name][j]
                    for r in refs:
                        b = est[r][j]
                        loss = (a - y[j]) ** 2
                        base = (b - y[j]) ** 2
                        rows.append(
                            dict(
                                split=s,
                                age=age,
                                scope=scope,
                                model=name,
                                ref=r,
                                n=len(j),
                                mean=a.mean(),
                                rate=y[j].mean(),
                                base=base.mean(),
                                brier=loss.mean(),
                                **stat(base - loss),
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "piedmontiteprice.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and age==32 and model=='total' and ref=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
