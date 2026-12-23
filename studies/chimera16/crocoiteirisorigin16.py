"""Separate direction and emission magnitude. Channel metadata is
retrospective only and never used in neural features."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteirispersonal16 import NAMES
from crocoiteirissource16 import FILE, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(OUT / "demosound-local.npz") as snd:
        u = f["u"]
        y = f["y"]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        ok = snd["available"][z["r"][u]].astype(bool)
        hidden = ~f["seen"]
        masks = dict(
            all=u >= 0,
            hidden=hidden,
            channel=ok,
            foot=ok & f["step"] & ~f["shot"],
            shot=f["shot"] & hidden,
            both=ok & f["shot"] & f["step"],
        )
        print([(k, v.sum()) for k, v in masks.items()])
        plan = units(dict(r=ids), r, masks)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            costs = {k: (v - y) ** 2 for k, v in pred.items()}
            score(rows, d, {"all": plan["all"]}, split, "overall", costs, NAMES, "real")
            score(
                rows,
                d,
                plan,
                split,
                "slice",
                {
                    k: v[:, [0, 2, 3, 6]]
                    for k, v in costs.items()
                    if k in ("enemy", "mute", "real", "team", "binary", "stale")
                },
                ["death", "late", "kill", "reply"],
                "real",
            )
            score(rows, d, {"channel": plan["channel"]}, split, "emission", costs, NAMES, "mute")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteirisorigin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
