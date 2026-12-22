"""Bastnasite. How soon will the fatal shot arrive, and from whom?

Score a 21-class prediction at every live slot. Every opposing gun
killer has four time bins through tick 79. Remaining cases including
later deaths and non-gun deaths take the other class. The primary
comparison is integrated versus detached timing at all impact clocks.
Compare also to exact killer timing shares from the training fold,
given the opponent probabilities. Equal impact weights. No filtering
by survival. Development only.
"""

import numpy as np
import pandas as pd
from allaniteledger16 import cached
from allanitescore16 import OUT, bank, boot, groups, read
from allanitewin16 import willow
from bastnasiteclock16 import EDGES, SPLIT, TEST, path, splits
from bastnasitenet16 import path as prior
from bastnasitescore16 import measure


def labels(z):
    target = z["labels"]["who"]
    step = np.searchsorted(EDGES, z["t"]["dt"])
    y = (target[:, :, None, None] == np.arange(5)[:, None]) & (step[:, :, None, None] == np.arange(4))
    np.testing.assert_array_equal(y.sum((2, 3)), target < 5)
    return y.astype(float)


def timing(p, y, live):
    def avg(a):
        return (a * live).sum(1) / live.sum(1)

    delta = p - y
    path_loss = (delta**2).sum((2, 3)) + delta.sum((2, 3)) ** 2
    when = (delta.sum(2) ** 2).sum(2) + delta.sum((2, 3)) ** 2
    out = dict(joint=avg(path_loss), when=avg(when))
    for k, t in enumerate(EDGES):
        r = delta[..., : k + 1].sum(3)
        out["fall" + str(t)] = avg(r.sum(2) ** 2)
        out["pair" + str(t)] = avg((r**2).sum(2) + r.sum(2) ** 2)
    return out


def main():
    z = bank()
    live = z["t"]["live"]
    y = labels(z)
    masks = groups(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        table = willow(z, s)[0]
        rates = cached(z, s)
        freq = np.zeros((len(y), 4))
        for a, b in zip(*splits(z["d"], z["t"], s), strict=True):
            counts = y[a].sum((0, 1, 2)) + 1
            freq[b] = counts / counts.sum()
        assert np.allclose(freq.sum(1), 1)
        earlier = read(z, s, "learn", prior)
        for k in ("integrate", "post", "frequency") + (TEST if s == "strict" else ()):
            if k == "frequency":
                p = earlier
                t = p["gun"][..., None] * freq[:, None, None]
            else:
                p = read(z, s, k, path)
                t = p["time"].astype(float)
            if k == "post":
                for col in ("count", "gun", "early", "both", "reply"):
                    np.testing.assert_allclose(p[col], earlier[col], atol=3e-6)
            np.testing.assert_allclose(t.sum(3), p["gun"], atol=1e-6)
            assert t.min() >= 0 and t.sum((2, 3)).max() <= 1.00001
            err = timing(t, y, live)
            if k != "frequency":
                costs = measure(z, p, rates, table)
                err.update(
                    {name: costs[name] for name in ("win", "pure", "counts", "sets", "reply", "peak", "lines", "early")}
                )
            if k == "integrate":
                main_cost = err
                continue
            for tag, i in masks.items():
                if k in TEST and tag not in ("all", "active", "multiple"):
                    continue
                for task, u in err.items():
                    if task in ("peak", "lines") and tag in ("all", "empty", "first_all"):
                        continue
                    a, b = main_cost[task][i], u[i]
                    rows.append(
                        dict(
                            split=s,
                            scope=tag,
                            ref=k,
                            task=task,
                            n=len(a),
                            score=a.mean(),
                            base=b.mean(),
                            **stats[tag](b - a),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bastnasitetime.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='post' and task=='joint'").to_string(index=False))


if __name__ == "__main__":
    main()
