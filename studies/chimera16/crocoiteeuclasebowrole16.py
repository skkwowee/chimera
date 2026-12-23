"""Compare the loss of map access, utility and the carrier with uniform identity pricing."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcroll16 import OUT, losses, score, units
from crocoiteeuclasebowprice16 import (
    SPLITS,
    blur,
    fit,
    load,
    observed,
    path,
    resources,
    rotate,
    shift,
    spread,
    store,
    truth,
)
from crocoiteeuclasegalefield16 import ITEMS, ROUTE


def roles(b):
    live = b["alive"]
    with np.load(ITEMS) as f:
        inv = f["inv"][:, 1].astype(float)
    with np.load(ROUTE) as f:
        lane = f["now"][:, :, :, 0]
    ally = (np.arange(10)[:, None] // 5 == np.arange(10) // 5) & ~np.eye(10, dtype=bool)
    others = (lane[:, None] * ally[None, :, :, None] * live[:, None, :, None]).max(2)
    sole = (lane - others).clip(0)
    shape = np.dstack([lane.max(2), sole.max(2), sole.sum(2)])
    raw = np.dstack([inv[:, :, :1], inv[:, :, 1:6].sum(2) / 4, inv[:, :, 6:10], shape])
    n = live.reshape(-1, 2, 5).sum(2).clip(1)
    total = (raw * live[:, :, None]).reshape(len(live), 2, 5, -1).sum(2)
    centered = (raw - np.repeat(total / n[:, :, None], 5, axis=1)) * live[:, :, None]
    return centered, total[:, 0] - total[:, 1]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
    groups = units(dict(r=ids), r, dict(all=keep))
    v, team = roles(b)
    kit, total = resources(b, z, 32)
    site = spread()
    index = observed(b)
    wrong = v[np.arange(len(v))[:, None], rotate(b["alive"])]
    rows = []
    with np.load(store("law")) as law, np.load(store("price")) as bank:
        for split in SPLITS:
            key = split + "_"
            p = bank[key + "base"]
            vals = {"base": losses(b["win"], p)}
            joint = law[key + "cue"]
            flat = blur(joint)
            for tag, x in (
                ("carrier", v[:, :, :1]),
                ("stock", v[:, :, 1:6]),
                ("site", v[:, :, 6:]),
                ("role", v),
                ("wrong", wrong),
                ("all", np.dstack([kit, v])),
            ):
                y = fit(b, split, keep, site, index, x, 2 * np.c_[total, team], joint, flat)
                for scale in (1, -1, 2):
                    vals[tag + str(scale)] = losses(b["win"], shift(p, y[:, 0], y[:, 1], scale))
            score(rows, d, groups, split, "role", vals, ["win", "log"], "base")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebowrole.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
