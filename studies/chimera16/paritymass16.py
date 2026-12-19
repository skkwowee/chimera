"""Decompose the change from original conditional to subset weights.

Within each series the original conditional round mass is proportional to
eligible snapshots divided by all scored snapshots in that round. Separately
equalize series mass, remove the eligible-count factor and remove the inverse
round-duration factor. Average marginal changes over all six orders. These are
arithmetic effects on fixed forecasts, not causal effects or deployable inputs.
"""

from itertools import permutations

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights
from scipy.special import expit, logit
from weightbuy16 import gear


def main():
    d = load_forecasts()[0]
    n = len(d)
    x = development()[1][:n, -1]
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n, 0]
    target = (gear(f[:, :, 0], f[:, :, 2])[0] <= -1000) & gear(x[:, :, 5], x[:, :, 7])[1] & (x[:, 0, 13] == 0)
    t = d.seconds.to_numpy()
    w = weights(d)
    keys = ["series", "demo", "round"]
    total = d.groupby(keys).seconds.transform("size").to_numpy()
    audit = pd.read_csv(OUT / "parityoffset.csv")
    rows = []
    for scope, mask in dict(target=target, mid=target & (t >= 40) & (t < 80)).items():
        z = d[mask]
        y = z.win.to_numpy()
        sid = pd.factorize(z.series)[0]
        original = w[mask] / w[mask].sum()
        subset = weights(z)
        mass = np.bincount(sid, weights=original)
        count = z.groupby(keys).seconds.transform("size").to_numpy()
        plans = {}
        for code in range(8):
            share = np.full(len(mass), 1 / len(mass)) if code & 1 else mass
            q = original.copy()
            if code & 2:
                q /= count
            if code & 4:
                q *= total[mask]
            plans[code] = q * (share / np.bincount(sid, weights=q))[sid]
        np.testing.assert_allclose(plans[0], original)
        np.testing.assert_allclose(plans[7], subset)
        for split in ("teams", "maps"):
            p = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"][mask]
            plus = expit(logit(p.clip(1e-7, 1 - 1e-7)) + 0.1)
            v = np.column_stack([y, p, y - p, (y - p) ** 2 - (y - plus) ** 2, count, total[mask]])
            means = {k: a @ v for k, a in plans.items()}
            check = audit.query("split==@split and scope==@scope and rule=='plus'").iloc[0]
            np.testing.assert_allclose(
                [*means[0][2:4], *means[7][2:4]],
                [check.original_gap, check.original_conditional, check.subset_gap, check.subset_gain],
                atol=1e-10,
            )
            effects = np.zeros((3, v.shape[1]))
            for order in permutations(range(3)):
                k = 0
                for i in order:
                    new = k | (1 << i)
                    effects[i] += (means[new] - means[k]) / 6
                    k = new
            np.testing.assert_allclose(effects.sum(0), means[7] - means[0], atol=1e-12)
            items = dict(
                original=means[0],
                equal_series=means[1],
                equal_rounds_within=means[6],
                subset=means[7],
                between_series=effects[0],
                within_eligible_count=effects[1],
                within_duration=effects[2],
            )
            for name, a in items.items():
                rows.append(
                    dict(
                        scope=scope,
                        split=split,
                        kind="change" if name.startswith(("between", "within")) else "level",
                        component=name,
                        t_win=a[0],
                        forecast=a[1],
                        gap=a[2],
                        plus_gain=a[3],
                        eligible_snapshots=a[4],
                        all_snapshots=a[5],
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "paritymass.csv", index=False)


if __name__ == "__main__":
    main()
