"""Vanadinite. Score two-seed compatibility refits at fixed route prices."""

import numpy as np
import pandas as pd
from mimetitefocus16 import development, estimate, forms, g, law, load, m, masks, read, roster
from vanadiniteangle16 import FILE


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    compact = np.c_[core, forms(z, w, core)["only"][0]]
    i, j = np.indices((6, 6)).reshape(2, -1)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        price = estimate(z, cv, compact, b - a)[:, j - i + 5]
        scores = {}
        for key, v in bank.items():
            if not key.startswith(split + "_"):
                continue
            mass = law(v[:, :36], z)
            win = (mass * price).sum(1)
            scores[key.split("_")[1]] = np.c_[
                v[:, 36:], ((mass - np.eye(36)[6 * a + b]) ** 2).sum(1), (win - z["win"]) ** 2
            ]
        print(split, {k: x.mean(0).round(7).tolist() for k, x in scores.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for x, y in [("base", k) for k in ("space", "near", "spread", "wrong", "forward", "back")] + [
                ("wrong", "space"),
                ("back", "forward"),
                ("space", "forward"),
            ]:
                if x in scores and y in scores:
                    g.summarize(
                        rows,
                        meta.iloc[ix],
                        "brier",
                        split,
                        scope,
                        x + "_vs_" + y,
                        ["triple", "responder", "trade", "counts", "win"],
                        scores[x][ix],
                        scores[y][ix],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "vanadinitespace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
