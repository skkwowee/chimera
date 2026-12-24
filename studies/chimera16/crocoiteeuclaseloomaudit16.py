"""Separate pre-existing alignment, acquisition, and other teammates, with explicit denominators."""

import numpy as np
import pandas as pd
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    p = read("pair", store)
    q = read("value", store)
    z = read("anchor", store)
    x = read("model", store)
    s = read("label", store)
    delay = f["delay"].reshape(-1, 2, 5)
    times = delay.min(2)
    paired = n["tick"][:, None] + times
    v = delay.argmin(2)
    for name, mask in dict(
        linked=s["linked"],
        other=s["unlinked"],
        ambiguous=s["both"] & ~s["ordered"],
        remaining=s["ordered"] & ~s["linked"] & ~s["unlinked"],
    ).items():
        rows.append(
            dict(
                scope="grid",
                group=name,
                reads=mask.sum(),
                rounds=len(np.unique(r[mask])),
                unique=len(np.unique(np.c_[r, paired, v][mask], axis=0)),
            )
        )
    aim, old, mid, turn = p["aim"].T
    u = p["u"]
    for name, mask in dict(
        all=u >= 0,
        held=(aim <= 10) & (old <= 10),
        acquired=(aim <= 10) & (old > 10),
        left=(aim > 10) & (old <= 10),
        off=(aim > 10) & (old > 10),
        far=p["spacing"] >= 400,
        close=p["spacing"] < 400,
    ).items():
        for group, ok in dict(all=u >= 0, clear=p["clear"], blocked=~p["clear"]).items():
            ix = np.where(mask & ok)[0]
            if not len(ix):
                continue
            trade = p["trade"][ix]
            hurt = p["hurt"][ix]
            rows.append(
                dict(
                    scope=group,
                    group=name,
                    reads=len(ix),
                    rounds=len(np.unique(p["r"][ix])),
                    unique=len(np.unique(u[ix])),
                    hurt=(hurt <= 64).sum(),
                    quick=(trade <= 8).sum(),
                    trade=(trade <= 128).sum(),
                    predicted=x["strict_aimtrade"][ix].mean(),
                    observed=(trade <= 128).mean(),
                    victory=q["win"][u[ix]].mean(),
                )
            )
    for name, mask in dict(trade=q["trade"], repeat=q["repeat"], neither=~(q["trade"] | q["repeat"])).items():
        rows.append(
            dict(
                scope="team",
                group=name,
                reads=mask.sum(),
                rounds=len(np.unique(r[z["i"][mask]])),
                victory=q["win"][mask].mean(),
                predicted=q["strict_gapwin"][mask].mean(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloomaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
