"""Switch flash features on only for a recent detonation. Exploratory subgroup follow-up."""

import numpy as np
import pandas as pd
from crocoiteeuclasesabletest16 import (
    CLOCKS,
    NAMES,
    OUT,
    SPLITS,
    baseline,
    costs,
    forecast,
    load,
    local,
    matched,
    old,
    path,
    score,
    units,
)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(local("fit")) as f, np.load(local("data")) as bank, np.load(old("gradient")) as g:
        for h in CLOCKS:
            k = str(h) + "_"
            active = (bank[k + "remain"] > 0) & a["live"]
            new = active & (bank[k + "age"] < h)
            for split in SPLITS:
                _, keep = matched(b, a, split, h)
                _, prior = baseline(g[split] * 1.025, h)
                p = forecast(f, split, h, prior, ("nonemotion", "dosemotion", "rotatemotion"))
                vals = dict(off=p["nonemotion"], always=p["dosemotion"])
                for name, gate in dict(
                    fresh=new,
                    short=active & (bank[k + "age"] < 16),
                    all=active,
                    stale=active & ~new,
                    strong=new & (bank[k + "remain"] > 1),
                    wrong=new,
                ).items():
                    q = p["rotatemotion" if name == "wrong" else "dosemotion"]
                    vals[name] = np.where(gate.any(1)[:, None], q, p["nonemotion"])
                groups = units(dict(r=ids), r, dict(all=keep))
                score(
                    rows, d, groups, split, "tick" + str(h), {j: costs(a, v) for j, v in vals.items()}, NAMES, "fresh"
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesableselect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
