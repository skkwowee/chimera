"""Euclase. Require one second before either player shoots or takes gun damage.

At a wound, predict a directed first positive hit in ticks 49 to
128 AND no gun shot or positive gun damage taken by either player
in ticks 1 to 63. Early failures remain negatives. Fit the chance
of quiet given this late hit on training examples only. Multiply by
the held directed late probability. Compare to a training frequency
and to mechanical multiplication by two half-second quiet forecasts.
Score every clock across all directed pairs before making calls.
First 5% threshold crossing per round, estimates from spectator data.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from euclasescore16 import OUT, SPLIT, K, V, boot, data, path, read
from inletrole16 import fit
from monaziteear16 import EARLY, splits
from scipy.special import expit


def main():
    z = data()
    t = z["t"]
    n = len(t["r"])
    with np.load(EARLY) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        a = f["event"][:, 0, :, :2].min(2)
    first = np.minimum(a[:, K], a[:, V])
    live = t["live"][:, K] & t["live"][:, V]
    i, e = np.where(live)
    k, j = K[e], V[e]
    y = z["hit_y"][i, e, 1]
    ok = first[i, e] >= 64
    truth = ok & y
    g = t["geom"][:, 3]
    p = t["pos"][:, :, 3]
    sig = t["signal"][:, :, :4].max(2)
    seen = g[:, :, :, 3].sum(2)

    def state(h):
        return np.c_[
            t["roles"][i, h, :2],
            (z["wait"][i, h] / 64).clip(0, 1.5),
            z["gun"][i, h, 8],
            seen[i, h] > 0,
            p[i, h, 14] > 0,
            p[i, h, 5] / 100,
            sig[i, h],
        ]

    x = np.c_[
        np.ones(len(i)), state(k), state(j), g[i, k, j, 0], g[i, k, j, 3], g[i, k, j, 6], g[i, j, k, 3], g[i, j, k, 6]
    ].astype(float)
    bootfn = boot(z, np.arange(n))
    out = []
    for s in SPLIT:
        p_ = read(z, s, "ready", path)
        prob = p_["hit"][i, e, 1].astype(float)
        rate = np.zeros(len(i))
        conditional = rate.copy()
        for tr, te in zip(*splits(z["d"], t, s), strict=True):
            a = tr[i] & y
            b = te[i]
            coef = fit(x[a], ok[a].astype(float), 30)
            rate[b] = ok[a].mean()
            conditional[b] = expit(x[b] @ coef)
        assert (rate > 0).all() and (conditional > 0).all()
        quiet = p_["turn"][i, k, 2] * p_["turn"][i, j, 2]
        base = np.bincount(i, (prob * rate - truth) ** 2, minlength=n)
        for model, factor in dict(rate=rate, conditional=conditional, quiet=quiet).items():
            pred = prob * factor
            loss = np.bincount(i, (pred - truth) ** 2, minlength=n)
            full = np.full((n, 50), -1.0)
            full[i, e] = pred
            best = full.max(1)
            a = np.flatnonzero(best >= 0.05)
            r = a[v.first(z["r"][a], t["clock"][a], best[a])]
            q = full[r].argmax(1)
            found = (first[r, q] >= 64) & z["hit_y"][r, q, 1]
            if s == "strict" and model == "conditional":
                for hit in [True, False]:
                    l = np.argmax(np.where(found == hit, best[r], -1))
                    row = r[l]
                    d = z["d"].iloc[z["r"][row]]
                    print(
                        d["map"],
                        d["round"],
                        t["clock"][row],
                        t["order"][row, [K[q[l]], V[q[l]]]],
                        first[row, q[l]],
                        best[row],
                        hit,
                    )
            out.append(
                dict(
                    split=s,
                    model=model,
                    n=n,
                    events=truth.sum(),
                    brier=loss.mean(),
                    base=base.mean(),
                    **bootfn(base - loss),
                    rounds=len(np.unique(t["r"])),
                    calls=len(r),
                    hits=found.sum(),
                    miss=(~found).sum(),
                    predicted=best[r].mean(),
                    observed=found.mean(),
                    lead=np.median(first[r, q][found]) / 64,
                )
            )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "euclaselead.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict'").to_string(index=False))


if __name__ == "__main__":
    main()
