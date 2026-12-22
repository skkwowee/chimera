"""Pyromorphite. Score the role-aware forecasts at a fixed route price."""

import numpy as np
import pandas as pd
from mimetitefocus16 import development, estimate, forms, g, law, load, m, masks, read, roster
from pyromorphiterole16 import FILE, inventory, targets


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    c4, kits = inventory(z, w)
    core, us, them, a, b = roster(z)
    compact = np.c_[core, forms(z, w, core)["only"][0]]
    first, reply, trade, *_, dead = targets(z)
    i, j = np.indices((6, 6)).reshape(2, -1)
    rows = []
    scopes = masks(z, w, us, them)
    scopes["held"] = np.flatnonzero(c4.any(1))
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        price = estimate(z, cv, compact, b - a)[:, j - i + 5]
        scores = {}
        for key, v in bank.items():
            if not key.startswith(split + "_"):
                continue
            mass = law(v[:, :36], z)
            win = (mass * price).sum(1)
            err = (v[:, 36:46] - dead) ** 2
            scores[key.split("_")[1]] = np.c_[
                err.sum(1) / z["live"].sum(1),
                (err * c4).sum(1),
                (err * kits).sum(1) / kits.sum(1).clip(min=1),
                (v[:, -1] - trade) ** 2,
                ((mass - np.eye(36)[6 * a + b]) ** 2).sum(1),
                (win - z["win"]) ** 2,
            ]
        print(split, {k: x.mean(0).round(7).tolist() for k, x in scores.items()}, flush=True)
        for scope, ix in scopes.items():
            for x, y in [
                ("blank", "full"),
                ("wrong", "full"),
                ("route", "full"),
                ("kit", "full"),
                ("blank", "route"),
                ("blank", "kit"),
            ]:
                if x in scores and y in scores:
                    g.summarize(
                        rows,
                        meta.iloc[ix],
                        "brier",
                        split,
                        scope,
                        x + "_vs_" + y,
                        ["player", "carrier_zero_if_absent", "kit_zero_if_absent", "trade", "counts", "win"],
                        scores[x][ix],
                        scores[y][ix],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphiteduty.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
