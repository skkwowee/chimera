"""Selenite. Which players explain the priced spectator result?

Keep +32 cases, a single conversion table and a product of ten
death marginals. Replace any subset of four roles by the corresponding
forecast from a cross-fitted logistic on public clock and side, both
rosters' resources, personal material and injury role. No motion,
activity, geography, age pooling or pair interaction in this baseline.
Average each Brier reduction over the 24 possible replacement orders.
The linked count law contributes a separate residual. This allocates
forecast differences. It cannot estimate the value of changing a play.
Each fit uses the same +32 development clocks at evaluation. No held
series from the target map in maps_series. Fixed-fit series resampling.
"""

from math import comb

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from ilmeniteprice16 import counts
from scipy.special import expit
from seleniteprice16 import OUT, SPLITS, bootstrap, development, earlier, joint, load, path, price, read, transfer


def reference(z, s, ally, roles):
    live = z["ten_live"]
    hp, armor, gear = z["32_ten_x"][:, -1, :, 5:8].transpose(2, 0, 1)
    own = np.stack([hp, armor, gear, hp <= 40, gear >= 3200, np.ones_like(hp)], 2)
    masks = (ally & live, ~ally & live)
    team = np.concatenate([(own * m[:, :, None]).sum(1) for m in masks], 1)
    i, j = np.where(live)
    x = np.c_[z["32_public"][i], team[i], own[i, j], roles[i, j], own[i, j] * roles[i, j, :1]]
    y = z["ten_y"][i, j, 2].astype("f")
    guess = np.zeros_like(hp, dtype=float)
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        a, b = tr[i], te[i]
        u = scale(x, a)(x)
        guess[i[b], j[b]] = expit(u[b] @ logistic(u[a], y[a]))
    assert (guess[live] > 0).all() and not guess[~live].any()
    return guess


def main():
    z = load()
    a = transfer(earlier())
    for k in ("train_maps_series", "test_maps_series"):
        z[k] = a[k][:, a["age"] == 32]
    slot = np.arange(10)[None, :]
    ally = slot // 5 == z["side"][:, None]
    victim = slot == z["v"][:, None]
    shooter = slot == z["ten_k"][:, None]
    masks = np.stack([victim, shooter, ally & ~victim, ~ally & ~shooter], 2)
    assert (masks.sum(2) == 1).all()
    series = bootstrap(development()[0], z["r"])
    rows = []
    for s in SPLITS:
        truth, card, bank = price(z, s, z["ten_y"].astype(float), ally, 32)
        q, r, _ = joint(z, read(z, path(s, "marginal")))
        null = reference(z, s, ally, masks)

        def score(law, card=card, truth=truth):
            return dict(counts=((truth - law) ** 2).sum(1), win=((card * law).sum(1) - z["win"]) ** 2)

        full = score(q)
        pack = []
        for u in range(16):
            use = masks[:, :, ((u >> np.arange(4)) & 1) == 1].any(2)
            pack.append(score(counts(z["ten_live"], np.where(use, r, null), z["side"])))
        for task in full:
            cost = np.stack([p[task] for p in pack])
            attribution = {}
            for j, name in enumerate(("victim", "shooter", "helpers", "opponents")):
                bit = 1 << j
                attribution[name] = sum(
                    (cost[k] - cost[k + bit]) / (4 * comb(3, k.bit_count())) for k in range(16) if not k & bit
                )
            np.testing.assert_allclose(sum(attribution.values()), cost[0] - cost[15], atol=1e-12)
            attribution.update(
                pair=attribution["victim"] + attribution["shooter"],
                rest=attribution["helpers"] + attribution["opponents"],
                product=cost[0] - cost[15],
                linked=cost[15] - full[task],
                total=cost[0] - full[task],
            )
            for role, v in attribution.items():
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        role=role,
                        n=len(v),
                        baseline=cost[0].mean(),
                        product=cost[15].mean(),
                        score=full[task].mean(),
                        **series(v),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seleniteroles.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict'").to_string(index=False))


if __name__ == "__main__":
    main()
