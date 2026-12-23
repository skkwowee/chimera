"""Stolzite. Transfer post-kill pricing to all development misses."""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align
from mimetitefocus16 import FILE, development, estimate, forms, g, law, load, m, masks, read, roster


def features(z, base):
    with np.load(RAYS) as f:
        x = f["pose"][align(f, z)]
    sign = np.where(z["u"] < 5, 1.0, -1.0)
    live = z["live"]
    d = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    mate = np.arange(10)[:, None] // 5 == np.arange(10) // 5

    def side(a):
        return np.stack([(a[:, i : i + 5] * live[:, i : i + 5]).sum(1) for i in (0, 5)], 1)

    def diff(a):
        return (a[:, 0] - a[:, 1]) * sign

    def ratio(a, c):
        return diff(np.log(a + c))

    gear = side(x[:, :, 7])
    armor = side(x[:, :, 6])
    count = side(live)

    def near(mask):
        valid = mask[None] & live[:, None, :]
        gap = np.where(valid, d, 5000).min(2)
        return diff(side(np.exp(-gap / 700)) / count)

    context = np.c_[near(mate & ~np.eye(10, dtype=bool)), near(~mate)]
    gearlog = ratio(gear, 225)
    vest = ratio(armor, 50)
    combined = np.c_[base, gearlog, vest, context]
    guns = np.c_[diff(side(x[:, :, 7] > 2898)), ratio(side(x[:, :, 7] > 2898), 0.5)]
    return dict(
        base=base,
        gear=np.c_[base, gearlog],
        armor=np.c_[base, vest],
        near=np.c_[base, context],
        both=np.c_[base, gearlog, vest],
        full=combined,
        guns=np.c_[combined, guns],
    )


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms = forms(z, w, core)
    compact = np.c_[core, arms["only"][0]]
    designs = features(z, compact)
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_none"], z) @ code
        pred = {k: (mass * estimate(z, cv, x, b - a)).sum(1) for k, x in designs.items()}
        loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for x, y in [("base", k) for k in designs if k != "base"] + [
                ("gear", "both"),
                ("both", "full"),
                ("full", "guns"),
            ]:
                g.summarize(
                    rows, meta.iloc[ix], "brier", split, scope, x + "_vs_" + y, ["win"], loss[x][ix], loss[y][ix]
                )
    pd.DataFrame(rows).to_csv(m.OUT / "stolziteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
