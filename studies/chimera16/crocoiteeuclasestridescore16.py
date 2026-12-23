"""Player, team and winner costs for motion ablations."""

import numpy as np
import pandas as pd
from crocoiteeuclasecuescore16 import (
    FILE,
    GRID,
    NAMES,
    OUT,
    SPLITS,
    development,
    ensemble,
    measures,
    pack,
    sample,
    score,
    units,
)
from crocoiteeuclasecuesource16 import FILE as SOURCE
from crocoiteeuclasestridenet16 import FILE as NET
from crocoiteeuclasestridenet16 import MODES, kinematics


def masks(a, b, z):
    x = b["x"]
    sight = x[:, :, 18] > 0
    seen = x[:, :, 59] > 0
    projected = x[:, :, [24, 30, 36, 65, 71, 77]].any(2)
    entry = ~(seen | sight).any(1) & projected.any(1)
    k = kinematics(z, b)["full"][0]
    col = b["live"].argmax(1)
    own = k[np.arange(len(col)), col]
    brake = own[:, 4] > 0
    fast = own[:, 0] > 1
    active = sight.any(1) | seen.any(1) | entry
    flag = dict(all=col >= 0, entry=entry, stop=brake & active, fast=fast & active, live_angle=active)
    plan = dict(
        all=a["q"] >= 0, active=a["duels"] > 0, entry=np.bincount(b["t"], weights=entry, minlength=len(a["q"])) > 0
    )
    return flag, plan


def predictions(f, c, key):
    vals = ensemble(f, key, MODES)
    vals.update(ensemble(c, key, ("clean", "foot")))
    return {k: v.mean(0) for k, v in vals.items()}


def compare(a, b, z, d, models, refs):
    rows = []
    meta = dict(r=z["r"][a["s"]])
    flags, context_flags = masks(a, b, z)
    actors = units(meta, b["q"], flags)
    plan = units(meta, a["q"], context_flags)
    y = b["y"][:, [2, 1, 0]]
    for split in SPLITS:
        key = split + "_"
        pp = models(key)
        ind = {k: (w - y) ** 2 for k, w in pp.items()}
        team = {
            k: measures(a["actual"], pack(a, w[:, 0]), a["project"], a[key + "combat"], a["win"]) for k, w in pp.items()
        }
        for ref, others in refs.items():
            keys = [ref, *others]
            score(rows, d, actors, split, "individual", {k: ind[k] for k in keys}, ["fraction", "dead", "kill"], ref)
            score(rows, d, plan, split, "team", {k: team[k] for k in keys}, NAMES, ref)
    return rows


def main():
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(SOURCE) as c, np.load(NET) as f:
        rows = compare(
            a,
            b,
            z,
            d,
            lambda key: predictions(f, c, key),
            dict(full=[*MODES, "clean"], clean=["speed", "brake", "bearing", "direct"]),
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasestridescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
