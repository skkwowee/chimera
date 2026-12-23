"""Disaggregate geometry by spectator visibility gates and compare forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcdata16 import prior, store
from crocoiteeuclasezenithnet16 import store as zen
from crocoiteeuclasezephyrscore16 import END, OUT, SPLITS, load, loss, path, score, unit, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        mask = f["mask"]
        y = f["y"].astype(float)
        ray = f["32_range"][:, :, 2] > 0
        smoke = f["32_range"][:, :, 4] > 0
    keep = a["32_valid"] & a["ok"]
    with np.load(zen("ray")) as f:
        align = f["32_now"][:, :, 0] > 0.5
    unseen = mask & ~ray
    groups = units(
        dict(r=ids),
        r,
        dict(
            all=keep,
            clear=keep & (mask & ray & align).any(1),
            hidden=keep & (unseen & align).any(1),
            other=keep & ~(mask & align).any(1),
        ),
    )
    with np.load(zen("precision")) as bank, np.load(store("net")) as net, np.load(store("gap")) as gap:
        for split in SPLITS:
            pred = {k: gap[split + "_" + k + "_64"] for k in ("raw", "back", "add", "context")}
            pred.update({k: net[split + "_" + k + "_64"] for k in ("cross", "current")})
            p = bank[split + "_forward_64"]
            pred["forward"] = p
            for key in ("context", "add"):
                q = pred[key]
                pred[key + "_time"] = unit(p) * q.sum(1, keepdims=True)
                pred[key + "_who"] = unit(q) * p.sum(1, keepdims=True)
            vals = {k: loss(a, y, m, 64) for k, m in pred.items()}
            score(rows, d, groups, split, "view", vals, END, "forward")
            score(rows, d, dict(all=groups["all"]), split, "view", vals, END, "raw")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearcview.csv", index=False, float_format="%.10f")
    counts = []
    for name, cat in (("clear", ray), ("smoke", ~ray & smoke), ("other", ~(ray | smoke))):
        for yes in (False, True):
            take = mask & cat & keep[:, None] & (align == yes)
            counts.append(
                dict(
                    category=name,
                    align=yes,
                    n=take.sum(),
                    hits=(y[take] * np.broadcast_to((a["lag"] <= 64)[:, None], take.shape)[take]).sum(),
                )
            )
    pd.DataFrame(counts).to_csv(OUT / "crocoiteeuclasearccount.csv", index=False)


if __name__ == "__main__":
    main()
