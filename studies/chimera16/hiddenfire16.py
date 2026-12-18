"""Directed first firearm damage within 32 ticks by snapshot visibility.

Both pair-first and globally first firearm hits count. Global ties share mass.
Exclude out-of-view and estimated flashed observers for comparable strata.
Wall takes precedence when a smoke also overlaps.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts
from perception16 import channels


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    x = h[:n, -1]
    live = x[..., 5] > 0
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    info = channels(h, True)
    r, a, b = np.where(valid & info["view"][:n, 1] & (info["flash"][:n, 1, :, None] <= 0))
    wall = ~info["wall"][r, 1, a, b]
    smoke = info["smoke"][r, 1, a, b]
    kind = np.select([wall, smoke], ["wall", "smoke"], default="visible")
    np.testing.assert_array_equal(kind == "visible", info["unimpaired"][r, 1, a, b])
    angle = degrees(x)[r, a, b]
    alignment = np.select([angle <= 5, angle <= 15], ["0_5", "5_15"], default="15_plus")
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r, -1, a] > 0
    spots = np.load(OUT / "spots-local.npy", mmap_mode="r")[r, -5:, a, b]
    history = np.select([spots[:, -1], spots[:, :-1].any(1)], ["now", "past"], default="none")
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, :, :, 0]
    hit = valid & (gun > 0) & (gun <= 32)
    tick = np.where(hit, gun, 999)
    opening = hit & (tick == tick.min((1, 2), keepdims=True))
    weight = opening / opening.sum((1, 2), keepdims=True).clip(min=1)
    df = pd.DataFrame(
        dict(
            row=r,
            series=dev.series.to_numpy()[r],
            sight=kind,
            angle=alignment,
            fire=np.where(shots, "yes", "no"),
            spot=history,
            damage=hit[r, a, b],
            first=weight[r, a, b],
        )
    )
    rows = []
    for keys in (
        ["sight"],
        ["sight", "fire"],
        ["sight", "spot"],
        ["sight", "angle"],
        ["sight", "angle", "fire"],
        ["sight", "angle", "fire", "spot"],
    ):
        for _, g in df.groupby(keys):
            rows.append(
                dict(
                    sight=g.sight.iloc[0],
                    angle=g.angle.iloc[0] if "angle" in keys else "all",
                    fire=g.fire.iloc[0] if "fire" in keys else "all",
                    spot=g.spot.iloc[0] if "spot" in keys else "all",
                    pairs=len(g),
                    windows=g.row.nunique(),
                    series=g.series.nunique(),
                    hits=g.damage.sum(),
                    rate=g.damage.mean(),
                    first_mass=g["first"].sum(),
                )
            )
    table = pd.DataFrame(rows)
    detail = table[(table.angle != "all") & (table.fire != "all") & (table.spot != "all")]
    assert detail.pairs.sum() == len(df) and detail.hits.sum() == df.damage.sum()
    print(
        table[
            ((table.angle == "all") & ((table.spot == "all") | (table.fire == "all")))
            | ((table.angle == "0_5") & (table.spot == "all"))
        ]
        .round(5)
        .to_string(index=False)
    )
    table.to_csv(Path(__file__).parent / "development" / "hiddenfire.csv", index=False)


if __name__ == "__main__":
    main()
