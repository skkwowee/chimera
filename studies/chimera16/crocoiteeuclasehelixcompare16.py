"""Controls for projected access, identity, step and shot events."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclasehelixproject16 import FILE as PROJECT
from crocoiteeuclasehelixproject16 import MODES
from crocoiteeuclasehelixreturn16 import costs, target
from crocoiteeuclasehelixscore16 import BOARD, FIELD, LAW, OUT, SIDE, SPLITS, distribution, load, losses, score


def main():
    rows = []
    b, z, d, plan = load()
    v, reply, lost, lag, _ = target(b)
    y = b["y"].any(2).astype(float)
    truth = distribution(y)
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(OUT / "demosound-local.npz") as a:
        covered = a["available"][ids[r]].astype(bool)
    sound = units(dict(r=ids), r, dict(sound=covered))
    with np.load(LAW) as a, np.load(PROJECT) as f, np.load(BOARD) as c, np.load(FIELD) as g:
        for split in SPLITS:
            key = split + "_"
            board = c[key + "base_table"]
            pp = {k: f[key + k] for k in MODES}
            pp["clock"] = a[key + "clock"]
            cost = {}
            timing = {}
            for k in [*pp, "field"]:
                if k == "field":
                    raw = g[key + k].astype(float)
                    p, mass = raw[:, :10], raw[:, 55:]
                else:
                    raw = pp[k]
                    p, mass = raw[:, :10], raw[:, 10:21]
                    err = costs((raw[:, 21:26], raw[:, 26:31]), reply, lost)
                    timing[k] = np.c_[err, ((raw[:, 35:] - (lag[:, None] <= np.arange(32, 129, 32))) ** 2).mean(1)]
                cost[k] = np.c_[
                    ((p - y) ** 2).sum(1),
                    ((p - y) @ SIDE) ** 2,
                    ((mass - truth) ** 2).sum(1),
                    losses(b["win"], (mass * board).sum(1)),
                ]
            for ref, others, scopes in [
                ("project", ["clock", "pad", "back", "rotate", "still", "field"], plan),
                ("project", ["nostep", "noshot", "quiet"], sound),
            ]:
                keys = [ref, *others]
                score(
                    rows,
                    d,
                    scopes,
                    split,
                    "roster",
                    {k: cost[k] for k in keys},
                    ["dead", "swing", "pmf", "win", "nll"],
                    ref,
                )
                score(
                    rows,
                    d,
                    scopes,
                    split,
                    "sequence",
                    {k: timing[k] for k in keys if k in timing},
                    ["reply", "lost", "held", "named", "held_named", "time"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehelixcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
