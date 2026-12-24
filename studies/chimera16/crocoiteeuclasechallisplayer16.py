"""First directional replay bookmark, matched controls and player sensitivity."""

import numpy as np
import pandas as pd
from crocoiteeuclasechallisbase16 import data, read, store, weave
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, f, *_ = data()
    a = read("data", weave)
    z = read("credit", store)
    s = read("shift", store)
    size = len(src)
    r = n["r"]
    tick = n["tick"]
    y = a["win"][:size]
    live = f["live"]
    dt = z["sent"]
    first = dt.min(1)
    rows = []
    for k, _, warp in forecasts(b, src):
        p = {name: s[k + name][:size, 0] for name in ["direct", "now", "motion", "old", "swap"]}
        p["warp"] = warp
        shift = p["now"] - p["direct"]
        side = shift < 0
        teammates = live & ((np.arange(10) >= 5) == side[:, None])
        gain = z[k + "swing"] * np.sign(shift[:, None])
        who = np.where(teammates, gain, -1).argmax(1)
        row = np.arange(size)
        lead = dt[row, who]
        correct = (lead == first) & (first <= 64) & ((dt == first[:, None]).sum(1) == 1)
        neutral = (
            ((dt == first[:, None]) & teammates).sum(1)
            / teammates.sum(1)
            * (first <= 64)
            * ((dt == first[:, None]).sum(1) == 1)
        )
        for scope, ok in [("all", r >= 0), ("quiet", ~z["recent"]), ("multi", teammates.sum(1) > 1)]:
            ids = np.flatnonzero((abs(shift) >= 0.04) & ok)
            order = ids[np.lexsort((tick[ids], r[ids]))]
            chosen = order[np.unique(r[order], return_index=True)[1]]
            keep = np.zeros(size, bool)
            keep[chosen] = True
            vals = {name: ((prob - y) ** 2)[:, None] for name, prob in p.items()}
            compare(rows, d, r, keep, 0, scope, k[:-1], vals, [("now", tag) for tag in p if tag != "now"], ["win"])
            for cut in [0, 0.02]:
                mark = keep & (gain[row, who] > cut)
                compare(
                    rows,
                    d,
                    r,
                    mark,
                    0,
                    scope,
                    k[:-1],
                    {"named": correct.astype(float)[:, None], "random": neutral[:, None]},
                    [("named", "random")],
                    [f"accuracy{cut}"],
                )
                if cut == 0.02 and scope == "multi" and k == "strict_":
                    for flag in [True, False]:
                        cases = np.flatnonzero(mark & (correct == flag))
                        for v in cases[np.argsort(-gain[cases, who[cases]])[:3]]:
                            print(r[v], tick[v], who[v], gain[v, who[v]], lead[v], first[v], y[v])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechallisplayer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
