"""Hiddenite. Score survival, low HP and fatal next hits from the original clock.

The primary late-hit test compares the factorization using low HP to
a direct logistic estimate. Evaluate every living player, averaging
within the clock. For plain, remove the low-health term from fatal
conversion. Wear uses probability of any further injury. Peer moves
the final forecast to another live teammate. Low-health error compares
to holding health constant and to assigning each initially high-HP
survivor a pooled training-fold chance of crossing given injury.
Fixed prediction series intervals on development only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from hiddenitenext16 import old, path, target
from prehnitescore16 import OUT, SPLIT, boot, data, read, scopes


def load(z, s):
    with np.load(path(s, "chain")) as f:
        p = dict(f)
    np.testing.assert_array_equal(z["t"]["e"], p["e"])
    # Recompute the known-low branch from the normalized casualty law.
    with np.load(old(s, "race")) as f:
        stay = z["t"]["live"] - f["death"].astype(float)
    fixed = z["hp"] <= 0.30
    np.testing.assert_allclose(p["low"][fixed], stay[fixed], atol=8e-4, rtol=0)
    p["low"] = np.where(fixed, stay, p["low"])
    return p


def main():
    z = data()
    t = z["t"]
    live = t["live"]
    hp, end, got, death, gap = target(t).transpose(2, 0, 1)
    low = (end <= 30) & (end > 0)
    high = hp > 30
    masks = scopes(z)
    stats = {key: boot(z, i) for key, i in masks.items()}
    rows = []
    for s in SPLIT:
        p = load(z, s)
        a = read(z, s, "race", old)
        stay = live - a["death"].astype(float)
        frozen = stay * (hp <= 30)
        pool = frozen.copy()
        risk = np.zeros_like(pool)
        for tr, te in zip(*v.splits(z["d"], t, s), strict=True):
            take = high[tr] & z["wound"][tr]
            pool[te] += high[te] * p["wound"][te] * low[tr][take].mean()
            risk[te] = live[te] * death[tr][live[tr]].mean()
        np.testing.assert_allclose(p["low"][~high], frozen[~high], atol=1.0e-6)
        assert np.all(p["low"][high] <= p["wound"][high] + 1.0e-6)
        refs = {k: p[k] for k in ("direct", "simple", "wear")}
        refs.update(peer=np.take_along_axis(p["first"], z["peer"], axis=1), rate=risk)
        for key, truth, other in [("first", death, refs), ("low", low, dict(frozen=frozen, pool=pool))]:

            def avg(a, live=live):
                return (a * live).sum(1) / live.sum(1)

            for name, pred in other.items():
                u = p[key].astype(float)
                loss = avg((u - truth) ** 2)
                prior = avg((pred.astype(float) - truth) ** 2)
                for tag, i in masks.items():
                    rows.append(
                        dict(
                            split=s,
                            scope=tag,
                            task=key,
                            ref=name,
                            n=len(i),
                            obs=avg(truth)[i].mean(),
                            mean=avg(u)[i].mean(),
                            score=loss[i].mean(),
                            base=prior[i].mean(),
                            **stats[tag](prior[i] - loss[i]),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hiddenitelate.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
