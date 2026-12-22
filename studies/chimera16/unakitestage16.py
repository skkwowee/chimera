"""Unakite. Channel refits and direction at fixed matchup estimates.
Only Geometry has transfer refits. Same active training clocks,
loss and mask as Unakite. Conditional direction uses named breaks
for diagnosis. Pair and fixed retain all matched ties and nulls.
"""

import numpy as np
import pandas as pd
from rubyscore16 import SPLITS, bootstrap, development, load, targets
from rubyscore16 import read as other
from unakitefight16 import components
from unakitepart16 import MAIN, OUT, TEST, path
from unakitescore16 import previous, read, score


def main():
    z, _ = load()
    d = development()[0]
    t = targets(z)
    prev = previous(z)
    rows = []
    for s in SPLITS:
        scores = {}
        p = {}
        for key in ("prior", "laneonly", "fresh") + MAIN + (TEST if s == "strict" else ()):
            if key in MAIN + TEST:
                i, q, w = other(z, s, key, path)
            else:
                i, q, w = read(z, s, key)
            g = np.flatnonzero(prev[i] != i)
            j = i[g]
            scores[key] = score(z, t, j, q[g], w[g])
            p[key] = components(q[g])
        a = t["source"][j]
        v = t["victim"][j]
        named = a < 10
        goal = a < 5
        ix = np.where(goal, a * 5 + v % 5, v * 5 + a % 5).clip(0, 24)
        row = np.arange(len(j))
        m, f, _ = p["fresh"]
        for key, (_, _, x) in p.items():
            scores[key]["direction"] = (x[row, ix] - goal) ** 2
            y = np.c_[m * f * (1 - x), m * f * x, 1 - m]
            label = np.where(named, ix + 25 * goal, 50)
            scores[key]["fixed"] = 1 + (y * y).sum(1) - 2 * y[row, label]
        np.testing.assert_allclose(scores["fresh"]["pair"], scores["fresh"]["fixed"], atol=1.0e-6)
        pairs = [("geometry", "prior"), ("laneonly", "geometry"), ("fresh", "geometry")]
        if s == "strict":
            pairs.extend(
                [(k, "prior") for k in TEST] + [("geometry", k) for k in TEST] + [("open", "range"), ("open", "aim")]
            )
        for task in ("pair", "fixed", "direction", "occurrence", "traded", "both", "win"):
            mask = named if task == "direction" else np.ones(len(j), bool)
            stat = bootstrap(d, z["r"][j[mask]])
            for model, ref in pairs:
                a = scores[ref][task][mask]
                b = scores[model][task][mask]
                rows.append(
                    dict(
                        split=s, model=model, ref=ref, task=task, n=len(a), base=a.mean(), score=b.mean(), **stat(a - b)
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "unakitestage.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and task=='pair'").to_string(index=False))


if __name__ == "__main__":
    main()
