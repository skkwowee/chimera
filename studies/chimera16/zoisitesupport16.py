"""Zoisite. Did a teammate's estimated coverage predict personal action?

All live decisions have equal weight. Restrict further to teammates
and then teammates of a player with a recorded loaded weapon delay
above eight ticks. The first coverage test keeps injury inventory
and ages the timer forward without seeing new weapon measurements.
Refit with identical dropout, targets and personal clocks. Series
uncertainty uses held development predictions.
"""

import numpy as np
import pandas as pd
from axiniteprice16 import OUT, bootstrap, development, load
from zoisitecover16 import MAIN, SPLITS, TASKS, TEST, align, groups, path


def main():
    z = load()
    z.update(align(z))
    d = development()[0]
    masks = {}
    for j, (group, m) in enumerate(groups(z).items()):
        for age in (0, 16, 32):
            ix = np.where(m & (z["age"][:, None] == age))[0]
            u, n = np.unique(ix, return_counts=True)
            if len(ix):
                masks[group, age] = u, n, j, bootstrap(d, z["r"][ix])
    rows = []
    for s in SPLITS:
        for k in MAIN + (TEST if s == "strict" else ()):
            with np.load(path(s, k)) as f:
                for c in ("r", "v", "tick", "age"):
                    np.testing.assert_array_equal(z[c], f[c])
                err = f["stat"].astype(float)
            if k == "cover":
                best = err
                continue
            for (scope, a), (u, n, j, stat) in masks.items():
                for t, task in enumerate(TASKS):
                    x, b = best[u, j, t], err[u, j, t]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            age=a,
                            ref=k,
                            task=task,
                            n=n.sum(),
                            score=x.sum() / n.sum(),
                            base=b.sum() / n.sum(),
                            **stat(np.repeat((b - x) / n, n)),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zoisitesupport.csv", index=False, float_format="%.10f")
    print(df.query("ref=='blank' and scope=='helper' and age==0 and task=='fast'").to_string(index=False))


if __name__ == "__main__":
    main()
