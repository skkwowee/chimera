"""Use predicted swing without fire flags while retaining shot-specific
attribution among team members. No winner labels enter the mixture."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancereconcile16 import allocate
from crocoiteeuclasefirehistory16 import FILE as HISTORY
from crocoiteeuclasefirescore16 import (
    FILE,
    GRID,
    MODES,
    NAMES,
    NET,
    OUT,
    development,
    ensemble,
    measures,
    pack,
    sample,
    score,
    units,
)


def forecasts(a, b, f, h, key):
    hp = a["hp"]
    pred = ensemble(f, key, MODES)
    full, raw, own, rival = [pack(a, pred[k].mean(0)[:, 0]) for k in ("full", "noshot", "actor", "rival")]
    prior = pack(a, a[key + "base"].mean(0)[:, 0])
    shot = h["own"][:, :, [2, 5]].max((1, 2)) > 0
    selected = np.zeros_like(hp, dtype=bool)
    selected[b["t"], b["u"]] = shot
    involved = np.where(selected, full, raw)
    reverse = np.where(selected, raw, full)
    combo = (full + raw) / 2
    pp = dict(
        full=full,
        noshot=raw,
        own=own,
        rival=rival,
        prior=prior,
        involved=involved,
        reverse=reverse,
        combo=combo,
        base=allocate(hp, prior, full),
        balanced=allocate(hp, prior, raw),
        select=allocate(hp, involved, raw),
        hybrid=allocate(hp, (prior + involved) / 2, raw),
    )
    return pp, shot


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(HISTORY) as h:
        q = a["q"]
        t, u = a["t"], a["u"]
        meta = dict(r=z["r"][a["s"]])
        groups = units(meta, q, dict(all=q >= 0))
        truth = a["actual"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp, shot = forecasts(a, b, f, h, key)
            pp["zero"] = np.zeros_like(truth)
            loss = {k: measures(truth, x, a["project"], a[key + "combat"], a["win"]) for k, x in pp.items()}
            for ref in ("full", "base"):
                score(rows, d, groups, split, ref, loss, NAMES, ref)
            actors = units(meta, q[t], dict(firing=shot, quiet=~shot))
            err = {k: (x - truth)[t, u] for k, x in pp.items()}
            score(
                rows, d, actors, split, "actor", {k: np.c_[e, e**2] for k, e in err.items()}, ["bias", "mse"], "noshot"
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefiregate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
