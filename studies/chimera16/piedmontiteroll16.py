"""Piedmontite. Reweight the joint casualty law by calibrated pair outcomes.

Retain the original distribution within each of four cases. If an
outcome has zero mass, redistribute its replacement weight proportionally
among supported outcomes. Apply identical training-only count prices.
Selected development spectator clocks only. Bootstrap by series.
"""

import numpy as np
import pandas as pd
import piedmontitevalue16 as v
from piedmontitepair16 import predict, select


def main():
    z = v.setup()
    v.opportunities(z)
    r, i, j, y, f = select(z)
    state = v.BITS[:, i].T.astype(int) + 2 * v.BITS[:, j].T.astype(int)
    d = z["d"]
    rounds = z["r"]
    t = z["t"]
    label = v.counts(z["count"], z["loss"][:, :5].sum(1), z["loss"][:, 5:].sum(1))
    rows = []
    idx = np.arange(len(r))
    first = v.first(rounds[r], t["clock"][r], -idx)
    for s in ("strict", "clean", "teams", "maps"):
        dist = predict(z, s, r, i, j, y, f)
        law = v.load(t, s, "joint")[0][r]
        base = np.stack([(law * (state == k)).sum(1) for k in range(4)], 1)
        np.testing.assert_allclose(base, dist["joint"], atol=2e-6)
        p = {k: np.zeros(len(r)) for k in ["joint", "magnitude", "direct", "half"]}
        train, test = v.folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
        a, b = v.splits(d, t, s)
        for h, (tr, te) in enumerate(zip(train, test, strict=True)):
            if s == "clean":
                ids = z["codes"]
                tr = tr & ~(z["overlap"][np.unique(ids[te])].max(0)[ids] > 0)
            u = tr[rounds]
            np.testing.assert_array_equal(u, a[h])
            use = b[h, r]
            ids = r[use]
            offset = v.offset(z, tr, False)
            x = v.intercept(np.c_[v.design(z["source"]["objective"], u), 0.45 * v.design(z["raw"], u)])
            w = v.fit(np.c_[x[u], label[u]], z["y"][u], 300, offset[u])
            price = v.expit(
                (offset[ids] + x[ids] @ w[: x.shape[1]])[:, None]
                + (v.count_grid(z["count"][ids]) @ w[x.shape[1] :])[:, v.STATE]
            )
            q = price * law[use]
            amount = np.stack([(q * (state[use] == k)).sum(1) for k in range(4)], 1)
            cond = amount / base[use].clip(1e-14)
            for key in dist:
                g = dist[key][use] * (base[use] > 0)
                p[key][use] = (g * cond).sum(1) / g.sum(1)
            np.testing.assert_allclose(p["joint"][use], q.sum(1), atol=2e-6)
        p["half"] = (p["magnitude"] + p["joint"]) / 2
        for group, g in dict(all=idx, first=first).items():
            sid, names = pd.factorize(d.series.to_numpy()[rounds[r[g]]])
            boot = np.random.default_rng(1607).multinomial(len(names), np.ones(len(names)) / len(names), 2000)
            for key in ("magnitude", "half", "direct"):
                truth = z["y"][r[g]]
                old = (truth - p["joint"][g]) ** 2
                loss = (truth - p[key][g]) ** 2
                delta = boot @ np.bincount(sid, old - loss) / (boot @ np.bincount(sid))
                low, high = np.quantile(delta, [0.025, 0.975])
                rows.append(
                    dict(
                        split=s,
                        scope=group,
                        model=key,
                        n=len(g),
                        unsupported=(base[g] <= 0).any(1).sum(),
                        base=old.mean(),
                        score=loss.mean(),
                        gain=(old - loss).mean(),
                        low=low,
                        high=high,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(v.OUT / "piedmontiteroll.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and model=='magnitude'").to_string(index=False))


if __name__ == "__main__":
    main()
