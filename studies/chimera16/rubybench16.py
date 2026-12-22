"""Ruby. Compare the older Quartz clocks directly to neural forecasts.

After seeing the primary Race scores, compare with the previous
Both_joint and its occurrence and direction components. Keep Quartz's
names and direction on a swap of occurrence and conversely. For
actor scoring, change occurrence and leave conditional naming alone.
Compare an equal three-network average and its equal blend with
Quartz. Development only. All intervals condition on fitted models.
"""

import numpy as np
import pandas as pd
from quartzcue16 import allocation, brier, data, design, fits, paths
from rubyscore16 import OUT, SPLITS, bootstrap, development, load, names, panels, read, targets, unpack, values


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    original, clocks = data()
    np.testing.assert_array_equal(z["kills"], original["kills"])
    fields, _, live = design(original, clocks, paths(original, clocks), 0)
    fields = {k: fields[k] for k in ("joint", "static")}
    rows = []
    for s in SPLITS:
        held, bank = fits(original, clocks, 0, fields, live, s)
        allocation(original, clocks, 0, fields, live, s, bank)
        pred = {}
        for key in ("race", "direct", "joint"):
            i, q, _ = read(z, s, key)
            g = panels(z, t, i)["even"]
            j = i[g]
            p = unpack(q[g])
            v = values(z, j, p)
            pred[key] = dict(side=np.c_[v["regain"], v["swing"]], actor=names(p))
        np.testing.assert_array_equal(clocks["h"][held], j)
        np.testing.assert_array_equal(clocks["when"][held].clip(max=129), t["lag"][j])
        np.testing.assert_array_equal((clocks["who"][held] + 11) % 11, (t["source"][j] + 11) % 11)
        side = clocks["lead"][held, None] == np.arange(2)
        assert np.array_equal(side[:, 0], (t["victim"][j] // 5 == z["i"][j] // 5))
        actor = clocks["who"][held, None] == np.arange(10)
        y = dict(side=side, actor=actor)
        resample = bootstrap(d, z["r"][j])
        pred["avg"] = {k: np.mean([a[k] for a in pred.values()], axis=0) for k in y}
        pred["quartz"] = {k: bank["both_joint"][k][held] for k in y}
        old = pred["quartz"]
        ave = pred["avg"]
        ratio = (ave["side"].sum(1) / old["side"].sum(1))[:, None]
        pred["occurrence"] = {k: old[k] * ratio for k in y}
        pred["direction"] = {k: ave[k] / ratio for k in y}
        pred["mix"] = {k: (ave[k] + old[k]) / 2 for k in y}
        for k, truth in y.items():
            for ref in ("quartz", "avg"):
                for name, law in pred.items():
                    if name == ref:
                        continue
                    p = law[k]
                    assert p.min() >= 0 and p.sum(1).max() < 1.00001
                    a = brier(pred[ref][k], truth)
                    b = brier(p, truth)
                    rows.append(
                        dict(
                            split=s,
                            task=k,
                            ref=ref,
                            model=name,
                            n=len(b),
                            base=a.mean(),
                            score=b.mean(),
                            hits=truth[np.arange(len(b)), p.argmax(1)].sum(),
                            forecast=p.max(1).mean(),
                            **resample(a - b),
                        )
                    )
        print(s, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rubybench.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
