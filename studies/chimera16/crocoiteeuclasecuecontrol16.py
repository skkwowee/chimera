"""Time, source and proximity falsifications with sight aligned at +24."""

import numpy as np
import pandas as pd
from crocoiteeuclasecuecross16 import context
from crocoiteeuclasecuescore16 import (
    CLOCK,
    FILE,
    GRID,
    NAMES,
    NET,
    OUT,
    SPLITS,
    bank,
    development,
    ensemble,
    measures,
    pack,
    sample,
    score,
    units,
)
from crocoiteeuclasecuesource16 import FILE as SOURCE
from crocoiteeuclasecuesource16 import MODES


def masks(a, b):
    step, active, seen, later = context(a, b)
    x = b["x"]
    t, u, v = b["t"], b["u"], b["v"]
    rival = step[t[:, None], v] & b["live"]
    own = step[t, u]
    exposed = x[:, :, 59].any(1)
    close = (rival & (x[:, :, 82] <= np.log1p(1200))).any(1)
    hidden = close & ~x[:, :, 18].any(1)
    flags = dict(all=t >= 0, own=own, quiet=~own, hidden=hidden, near=close, exposed=exposed)
    shared = (active & later).any((1, 2))
    return flags, dict(all=a["q"] >= 0, steps=step.any(1), crossing=shared)


def predictions(f, c, new, key):
    old = bank(f, c, key)
    d = ensemble(new, key, MODES)
    d.update({k: old[k] for k in ("none", "sfd", "f")})
    return {k: v.mean(0) for k, v in d.items()}


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(CLOCK) as c, np.load(NET) as f, np.load(SOURCE) as new:
        meta = dict(r=z["r"][a["s"]])
        flags, context_flags = masks(a, b)
        actors = units(meta, b["q"], flags)
        plan = units(meta, a["q"], context_flags)
        y = b["y"][:, [2, 1, 0]]
        for split in SPLITS:
            key = split + "_"
            pp = predictions(f, c, new, key)
            ind = {k: (w - y) ** 2 for k, w in pp.items()}
            team = {
                k: measures(a["actual"], pack(a, w[:, 0]), a["project"], a[key + "combat"], a["win"])
                for k, w in pp.items()
            }
            for ref, others in dict(
                clean=["rich", "foot", "none"], rich=["rotate", "old", "sfd"], foot=["sham", "f"]
            ).items():
                keys = [ref, *others]
                score(
                    rows, d, actors, split, "individual", {k: ind[k] for k in keys}, ["fraction", "dead", "kill"], ref
                )
                score(rows, d, plan, split, "team", {k: team[k] for k in keys}, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecuecontrol.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
