"""Where does armor add to an injury-time win prediction?

Development only. Use live inventory per survivor at the half-second
landmark, not opening spend. Pistol proxies are rounds 1 and 13. Each
round gets one vote within a slice. Slices can overlap. The contribution
panel instead zeros errors outside each slice before averaging over all
rounds, so additive shares across a partition sum to the overall gain.
Even means mean equipment values within 500, equal means equal live
counts. Balanced meets both restrictions. Missing means any survivor
lacks armor. Except for the injured side split, these exclude pistol
rounds. Armed adds the count and HP of armored survivors. History and
rotation keep these prices fixed, changing only the margin forecast.

Intervals resample series with predictions fixed. No causal claims.
"""

import numpy as np
import pandas as pd
from crocoiteaidarmor16 import designs
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth


def slices(d, z):
    live = z["live"].reshape(-1, 2, 5)
    n = live.sum(2)
    x = z["x"][:, 2]
    gear = (x[:, :, 7].reshape(live.shape) * live).sum(2) / n
    armor = ((x[:, :, 6].reshape(live.shape) > 0) & live).sum(2)
    pistol = np.isin(d["round"].to_numpy()[z["r"]], [1, 13])
    even = np.abs(gear[:, 0] - gear[:, 1]) <= 500
    equal = n[:, 0] == n[:, 1]
    balanced = ~pistol & even & equal
    full = (n == armor).all(1)
    t = z["j"] < 5
    return dict(
        pistol=pistol,
        nonpistol=~pistol,
        even=~pistol & even,
        uneven=~pistol & ~even,
        equal=~pistol & equal,
        unequal=~pistol & ~equal,
        balanced=balanced,
        balanced_full=balanced & full,
        balanced_missing=balanced & ~full,
        all_armored=~pistol & full,
        missing=~pistol & ~full,
        missing_even=~pistol & ~full & even,
        missing_uneven=~pistol & ~full & ~even,
        t_injured=t,
        ct_injured=~t,
        t_missing=~pistol & t & ~full,
        ct_missing=~pistol & ~t & ~full,
        t_richer=~pistol & ~even & (gear[:, 0] > gear[:, 1]),
        ct_richer=~pistol & ~even & (gear[:, 1] > gear[:, 0]),
    )


def main():
    d, z, bank = data()
    delta = truth(z)[1]
    y = d.win.to_numpy()[z["r"]].astype(float)
    arms = designs(z)
    masks = slices(d, z)
    units = groups(z)
    views = {k: units[k] for k in ("round", "first", "closed", "open")}
    views.update({k: plans(z, mask)["round"] for k, mask in masks.items()})
    rows = []

    def compare(split, cv):
        costs = {key: price(arms[key], y, delta, cv)[0] for key in ("base", "armor", "count", "armed")}

        def error(arm, motion):
            return ((bank[split + "_" + motion][:, 10:21] * costs[arm]).sum(1) - y) ** 2

        base, armor, count, armed = [error(key, "geometry") for key in costs]
        cues = error("armed", "full")
        wrong = error("armed", "wrong")
        left = np.column_stack([base, base, base, count, armed, wrong])
        right = np.column_stack([armor, count, armed, armed, cues, cues])
        keys = [
            "base_vs_armor",
            "base_vs_count",
            "base_vs_armed",
            "count_vs_armed",
            "armed_vs_history",
            "rotated_vs_history",
        ]

        def report(panel, k, view, keep):
            ids, reduce = view
            g.summarize(
                rows,
                d.iloc[ids].reset_index(drop=True),
                panel,
                split,
                k,
                "win",
                keys,
                reduce(left * keep),
                reduce(right * keep),
            )

        for key, unit in views.items():
            report("brier", key, unit, 1)
        for key, mask in masks.items():
            report("contribution", key, units["round"], mask[:, None])

    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        compare(split, cv)
    out = pd.DataFrame(rows)
    for _split, v in out.groupby("split"):
        subset = v[v.panel == "contribution"]
        overall = v[v.scope == "round"].difference.to_numpy()
        for parts in [["pistol", "all_armored", "missing"], ["pistol", "even", "uneven"], ["t_injured", "ct_injured"]]:
            np.testing.assert_allclose(
                sum(subset[subset.scope == p].difference.to_numpy() for p in parts), overall, atol=1e-10
            )
    out.to_csv(m.OUT / "crocoitebuystrata.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
