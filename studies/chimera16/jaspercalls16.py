"""Jasper. First spectator calls per round and side.

Predict the first casualty or the first casualty and at least one
loss on the other team. Opposite deaths can be simultaneous and
need not be trades. Lead measures time to first death. Do not filter by future events for alerting.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from jasperprice16 import OUT, load, path, read, targets


def probs(z, k):
    p = read(z, path("strict", k))
    a = p[:, :, :10]
    q = p[:, :, 11:111].reshape(*a.shape, 10)
    enemy = np.arange(10)[None, :] // 5 != np.arange(10)[:, None] // 5
    both = a * (1 - (1 - q * enemy).prod(3))
    return a.mean(0), both.mean(0)


def lists():
    z = load()
    f, g = probs(z, "linked")
    u, v = probs(z, "blind")
    ids = np.arange(len(f))
    who = targets(z)
    pair = (np.arange(10) == z["v"][:, None]) | (np.arange(10) == z["ten_k"][:, None])
    side = z["r"] * 2 + z["side"]
    for key, cut in [("first", 0.65), ("elsewhere", 0.15), ("exchange", 0.14), ("outside", 0.06)]:
        extra = key in ("elsewhere", "outside")
        both = key in ("exchange", "outside")
        p, ref = (g, v) if both else (f, u)
        name = (p * (~pair if extra else True)).argmax(1)
        score = p[ids, name] * (~pair[ids, name] if extra else True)
        ix = first(side, z["tick"], score, score >= cut)
        death = z["ten_death"][ix]
        other = np.where(np.arange(10) // 5 != name[ix, None] // 5, death, 999).min(1)
        good = (who[ix] == name[ix]) & ((other < 999) if both else True)
        yield z, key, cut, p, ref, name, ix, good, other


def main():
    rows = []
    for z, k, c, p, _, names, ix, good, other in lists():
        j = ix[good]
        lag = z["ten_death"][j, names[j]] / 64
        eligible = len(np.unique(z["r"] * 2 + z["side"]))
        rows.append(
            dict(
                task=k,
                cut=c,
                eligible=eligible,
                calls=len(ix),
                coverage=len(ix) / eligible,
                hits=good.sum(),
                miss=(~good).sum(),
                observed=good.mean(),
                pred=p[ix, names[ix]].mean(),
                lead=np.median(lag),
                half=(lag >= 0.5).sum(),
                second=(lag >= 1).sum(),
                paired=(other[good] < 999).sum(),
                won=z["win"][j].sum(),
            )
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "jaspercalls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
