"""Raspite. Compare event histories and motion in a compact roster
model holding the same train-only round prices and routes fixed.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align
from mimetitebridge16 import development, forms, g, law, load, m, masks, read, roster
from mimetitefinal16 import estimate
from raspiteroster16 import FILE


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms = forms(z, w, core)
    compact = np.c_[core, arms["only"][0]]
    with np.load(RAYS) as f:
        pos = f["pose"][align(f, z), :, :3]
    gap = np.linalg.norm(pos[:, :5, None] - pos[:, None, 5:], axis=3)
    near = np.exp(-gap / 500) * z["live"][:, :5, None] * z["live"][:, None, 5:]
    space = (
        np.c_[near.max(2).sum(1), near.sum((1, 2))]
        * (np.where(z["u"] < 5, 1.0, -1.0) / z["live"][:, :5].sum(1).clip(min=1))[:, None]
    )
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cost = estimate(z, cv, compact, b - a)
        richer = estimate(z, cv, np.c_[compact, space], b - a)
        pred = {}
        for name in ("stride", "current", "reverse", "noevents"):
            if split + "_" + name not in bank:
                continue
            mass = law(bank[split + "_" + name][:, :36], z) @ code
            pred[name] = (cost * mass).sum(1)
            if name == "stride":
                pred["proximity"] = (richer * mass).sum(1)
        loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for k, c in [("current", "stride"), ("reverse", "stride"), ("noevents", "stride"), ("stride", "proximity")]:
                if k in loss:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][ix], loss[c][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "raspiteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
