"""Erythrite. What does a one-for-one predict, conditional on the score?
Select the first reading per round and manpower state. Fit a price on
training examples only, then contrast hypothetical equal losses and no
losses at each held reading. These are model contrasts, not effects of
forcing a trade. Report actual selected outcomes as descriptive checks.
"""

import numpy as np
import pandas as pd
from erythriteprice16 import FILE, changes, development, fit, g, law, m, read, roster
from seranditescore16 import e


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    core, us, them, a, b = roster(z)
    x, y = np.indices((6, 6)).reshape(2, -1)
    obs = changes(us, them, a, b)
    hypothetical = changes(us[:, None], them[:, None], x, y)
    rows = []
    eligible = (us >= 2) & (them >= 2)
    masks = {"ahead": us > them, "level": us == them, "behind": us < them}
    for left, right in ((2, 2), (2, 3), (3, 2), (3, 3), (4, 4), (5, 5)):
        masks[f"{left}v{right}"] = (us == left) & (them == right)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cost = fit(z, cv, core, obs, hypothetical, [0, 2, 3, 4])
        gain = cost[:, 7] - cost[:, 0]
        mass = law(arms[split + "_split"], z)
        for tag, mask in masks.items():
            i = e.first_crossing(z, (eligible & mask).astype(float), 1)
            if not len(i):
                continue
            _, ids = np.unique(meta.series.to_numpy()[i], return_inverse=True)
            n = ids.max() + 1
            weights = np.random.default_rng(516).multinomial(n, np.full(n, 1 / n), size=2000)
            samples = (weights @ np.bincount(ids, weights=gain[i])) / (weights @ np.bincount(ids))
            none = i[(a[i] == 0) & (b[i] == 0)]
            equal = i[(a[i] == 1) & (b[i] == 1)]
            rows.append(
                dict(
                    split=split,
                    scope=tag,
                    n=len(i),
                    series=n,
                    quiet_price=cost[i, 0].mean(),
                    equal_price=cost[i, 7].mean(),
                    contrast=gain[i].mean(),
                    low=np.quantile(samples, 0.025),
                    high=np.quantile(samples, 0.975),
                    forecast=mass[i, 7].mean(),
                    quiet=len(none),
                    quiet_won=z["win"][none].sum(),
                    equal=len(equal),
                    equal_won=z["win"][equal].sum(),
                )
            )
    pd.DataFrame(rows).to_csv(m.OUT / "erythriteequal.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
