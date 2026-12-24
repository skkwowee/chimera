"""First spectator alert per round when one player's current angle raises their shooter probability."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read, store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", filament)
    rows = []

    from crocoiteeuclasehankdistill16 import weave

    h = read("data", weave)
    p = read("pair", filament)
    a = read("refresh", store)
    i, j = np.where(a["live"])
    tick = n["tick"][i]
    hit = (f["state"][i] > 0) & (f["a"][i] == j)
    team = np.where(j < 5, 1, -1)
    for k, _, _ in forecasts(b, src):
        m = f[k + "nowmass"]
        e = p["i"]
        prob = p[k + "now"] * m[e, 1 + (p["u"] >= 5).astype(int)]
        cur = np.bincount(e * 10 + p["u"], weights=prob, minlength=len(r) * 10).reshape(-1, 10)[i, j]
        win = f[k + "nowdirect"][i]
        for name in ["fixed", "wrong", "moved"]:
            prior = a[k + name][i, j]
            shift = cur - prior[:, 0]
            value = (win - prior[:, 2]) * team
            for cut in [0.05, 0.1, 0.2, 0.3]:
                for aligned in [False, True]:
                    ix = np.flatnonzero((shift >= cut) & ((value >= 0.02) if aligned else True))
                    if not len(ix):
                        continue
                    order = ix[np.lexsort((j[ix], -shift[ix], tick[ix], r[i[ix]]))]
                    pick = order[np.unique(r[i[order]], return_index=True)[1]]
                    ok = pick[hit[pick]]
                    dt = f["dt"][i[ok]] / 64
                    ids, g = np.unique(d.series.to_numpy()[r[i[pick]]], return_inverse=True)
                    w = np.random.default_rng(1311).multinomial(len(ids), np.ones(len(ids)) / len(ids), size=2500)
                    lo, hi = np.quantile(w @ np.bincount(g, weights=hit[pick]) / (w @ np.bincount(g)), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            name=name,
                            cut=cut,
                            aligned=aligned,
                            eligible=len(np.unique(r)),
                            calls=len(pick),
                            hits=len(ok),
                            false=len(pick) - len(ok),
                            predicted=cur[pick].mean(),
                            frozen=prior[pick, 0].mean(),
                            observed=hit[pick].mean(),
                            low=lo,
                            high=hi,
                            median=np.median(dt) if len(dt) else None,
                            half=sum(dt >= 0.5),
                            second=sum(dt >= 1),
                            win_shift=value[pick].mean(),
                            team_win=((y[i[pick]] > 0.5) == (team[pick] > 0)).mean(),
                        )
                    )
                    if name == "fixed" and cut == 0.2 and k == "strict_" and aligned:
                        for z in pick:
                            q = i[z]
                            player = j[z]
                            print(
                                r[q],
                                tick[z],
                                player,
                                round(prior[z, 0], 3),
                                round(cur[z], 3),
                                round(value[z], 3),
                                hit[z],
                                f["dt"][q],
                                y[q],
                                np.round(h["x"][q, [0, -1], player, 5], 1),
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehankalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
