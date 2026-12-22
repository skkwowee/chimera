"""Zoisite. Limit short forecasts during a recorded weapon transition.

If the delay of a loaded gun exceeds 32 ticks or the active item
changed since injury, cap the short shot and hit forecasts by the
matching training frequency with a Beta(1,1) prior. This exploratory
rule was inspired by the development diagnostics. Compare original,
stale and wrong-player estimates. No future survival filter.
"""

import numpy as np
import pandas as pd
from clinozoisitescore16 import OUT, bootstrap, development, load, transfer
from ilmeniteten16 import indices
from zoisitenet16 import SPLITS, align, path


def predict(z, age, s, condition, y):
    n = condition.sum(1)
    hits = (condition * y).sum(1)
    rate = np.ones(len(n))
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        m = tr & (z["age"] == age)
        rate[te] = (hits[m].sum() + 1) / (n[m].sum() + 2)
    return np.where(condition, rate[:, None], 1.0)


def main():
    z = transfer(load())
    live = z["ten_live"]
    d = development()[0]
    now = align(z)
    old = align(z, True)
    locked = now["loaded"] & (now["wait"] > 32)
    stale = old["loaded"] & (old["wait"] > 32)
    changed = (now["gun"] != old["gun"]) & live
    rows = []
    peer = (np.arange(len(live))[:, None], indices(live))
    for s in SPLITS:
        with np.load(path(s, "ready")) as f:
            for c in ("r", "tick", "v", "age"):
                np.testing.assert_array_equal(z[c], f[c])
            full = {k: f[k].astype(float) for k in ("shot", "fast")}
        for a in (0, 16, 32):
            sub = live & (z["age"] == a)[:, None]
            stats = {}
            for group, m in dict(
                all=sub,
                capped=sub & (locked | changed),
                helper=sub & (np.arange(10) // 5 == z["side"][:, None]) & (np.arange(10) != z["v"][:, None]),
            ).items():
                stats[group] = m, bootstrap(d, z["r"][np.where(m)[0]])
            for task, j in dict(shot=3, fast=5).items():
                y = z["ten_y"][:, :, j]
                p = full[task]
                timer = predict(z, a, s, locked, y)
                switch = predict(z, a, s, changed & ~locked, y)
                bound = np.minimum(timer, switch)
                goal = np.minimum(p, bound)
                for key, v in dict(
                    uncapped=p,
                    stale=np.minimum(p, predict(z, a, s, stale, y)),
                    timer=np.minimum(p, timer),
                    peer=np.minimum(p, bound[peer]),
                ).items():
                    for group, (m, stat) in stats.items():
                        old_loss, new = (v[m] - y[m]) ** 2, (goal[m] - y[m]) ** 2
                        rows.append(
                            dict(
                                split=s,
                                age=a,
                                task=task,
                                scope=group,
                                ref=key,
                                n=len(new),
                                raw=v[m].mean(),
                                pred=goal[m].mean(),
                                rate=y[m].mean(),
                                alerts=(v[m] >= 0.3).sum(),
                                after=(goal[m] >= 0.3).sum(),
                                lost=((v[m] >= 0.3) & (goal[m] < 0.3) & y[m]).sum(),
                                base=old_loss.mean(),
                                score=new.mean(),
                                **stat(old_loss - new),
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "zoisitegate.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and age==32 and ref=='uncapped' and task=='shot'").to_string(index=False))


if __name__ == "__main__":
    main()
