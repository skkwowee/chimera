"""Separate count, exposed living value, HP-gear product and armor.
All differences CT minus T. Refit after each change, keeping the
casualty margin predictions fixed. Compare direct on the same context.
"""

import numpy as np
import pandas as pd
from adamitenet16 import rotate
from crocoiteaidprice16 import inventory
from crocoiteaidscore16 import base, data, g, groups, m, price, truth


def designs(z):
    x = base(z)
    _, extra, old = inventory(z)
    pose = z["x"][:, 2]
    live = z["live"]
    hp = pose[:, :, 5] / 100
    gear = pose[:, :, 7] / 4500
    peer = rotate(live)
    sign = 2 * (np.arange(10) >= 5) - 1

    def gap(v):
        return (v * live * sign).sum(1)

    def shift(v):
        return np.take_along_axis(v, peer, axis=1)

    def expose(time):
        opposing = sign[:, None] != sign[None, :]
        return (z["clear"][:, time] & live[:, :, None] & live[:, None, :] & opposing).any(1)

    def cat(*cols):
        return np.column_stack([x, *cols])

    count, exposed, value, armor = extra.T
    np.testing.assert_allclose(exposed, gap(expose(2) * gear * hp), atol=1e-6)
    return dict(
        base=x,
        count=cat(count),
        exposed=cat(exposed),
        value=cat(value),
        armor=cat(armor),
        broad=cat(extra),
        nocount=cat(extra[:, 1:]),
        unseen=cat(count, value, armor),
        earlier=cat(count, gap(expose(1) * gear * hp), value, armor),
        wrong=cat(count, gap(expose(2) * shift(gear * hp)), value, armor),
        gearshift=cat(count, exposed, gap(shift(gear) * hp), armor),
        novalue=cat(count, exposed, armor),
        noarmor=cat(count, exposed, value),
        pair=cat(value, armor),
        old=cat(old, exposed, value, armor),
    )


def main():
    d, z, bank = data()
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1]
    units = groups(z)
    rows = []
    arms = designs(z)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        scores = {}
        for key, x in arms.items():
            cost, direct = price(x, win, delta, cv)
            scores[key] = (bank[split + "_full"][:, 10:21] * cost).sum(1)
            if key in ("base", "broad"):
                scores[key + "direct"] = direct
                for tag in ("plain", "geometry"):
                    scores[key + tag] = (bank[split + "_" + tag][:, 10:21] * cost).sum(1)
        for scope, (r, reduce) in units.items():
            err = {name: reduce(((p - win) ** 2)[:, None]) for name, p in scores.items()}
            for name, v in err.items():
                if name != "broad":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "price",
                        split,
                        scope,
                        name + "_vs_broad",
                        ["win"],
                        v,
                        err["broad"],
                    )
            if scope == "round":
                print(split, {k: round(v.mean(), 6) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteaidstate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
