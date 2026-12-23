"""Compare directed approach timing with reverse motion, altered heading and teammate coverage."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcdata16 import store
from crocoiteeuclasezenithnet16 import prior
from crocoiteeuclasezenithnet16 import store as zen
from crocoiteeuclasezephyrscore16 import END, OUT, SPLITS, load, loss, path, score, unit, units


def models(net, bank, split):
    old = bank[split + "_forward_64"]
    yield "forward", old
    for key in ("basic", "current", "cross", "frozen", "reverse", "wrong", "relative", "team", "plus", "full"):
        p = net[split + "_" + key + "_64"]
        yield key, p
        if key in ("cross", "full", "plus"):
            yield key + "_mix", (p + old) / 2
            yield key + "_identity", unit(p) * old.sum(1, keepdims=True)
            yield key + "_timing", unit(old) * p.sum(1, keepdims=True)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        y = f["y"].astype(float)
    with np.load(store("data")) as f:
        direct = np.maximum(f["32_cross"][:, :, 1], f["32_cross"][:, :, 4])
        back = f["32_team"][:, :, 0]
        focus = f["32_team"][:, :, 1]
    hot = direct >= 0.2
    cover = (hot & (back >= 0.2)).any(1)
    stack = (hot & (focus >= 0.2)).any(1)
    keep = a["32_valid"] & a["ok"]
    groups = units(
        dict(r=ids),
        r,
        dict(
            all=keep,
            cover=keep & cover,
            stack=keep & stack,
            lone=keep & hot.any(1) & ~(cover | stack),
            cold=keep & ~hot.any(1),
        ),
    )
    with np.load(zen("precision")) as bank, np.load(store("net")) as net:
        for split in SPLITS:
            vals = {
                k: np.c_[loss(a, y, m, 64), (m.sum(1) - (a["lag"] <= 64)) ** 2] for k, m in models(net, bank, split)
            }
            score(rows, d, dict(all=groups["all"]), split, "arc", vals, END + ["event"], "cross")
            small = {
                k: vals[k]
                for k in ("cross", "team", "forward", "plus", "full", "full_mix", "full_identity", "full_timing")
            }
            score(rows, d, groups, split, "arc", small, END + ["event"], "forward")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearcscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
