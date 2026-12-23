"""One chronological spectator decision per round. Allow abstention
when a return and a second kill receive similar probability."""

import numpy as np
import pandas as pd
from crocoitebondrace16 import OUT, development, features, first, g, predict, sample, target


def main():
    d = development()[0]
    z = sample()
    s, y, lag = target(z)
    x = features(z, s)("full")
    p = z["p"][s]
    live = z["x"][s, 4, :, 5] > 0
    enemy = live & (p[:, None] // 5 != np.arange(10) // 5)
    seen = z["view"][s, 3, :, p] & enemy
    smoke = z["veil"][s, 3, :, p] & enemy
    blind = (z["x"][s, 4, :, 14] > 0) & enemy
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        prob = predict(x, np.eye(6)[y], (tr[:, s], te[:, s]))
        pick = 1 + prob[:, 1:3].argmax(1)
        v = prob[:, 1:3].max(1)
        gap = v - prob[:, 1:3].min(1)
        for cut in (0.3, 0.4, 0.5, 0.6):
            for delta in (0, 0.2, 0.4):
                called = first(z["r"][s], z["t"][s], (v >= cut) & (gap >= delta), v)
                for scope, mask in dict(
                    all=s >= 0,
                    reply=pick == 1,
                    repeat=pick == 2,
                    screened=~seen.any(1),
                    clear=seen.any(1),
                    smoke=smoke.any(1),
                    flash=blind.any(1),
                ).items():
                    j = called[mask[called]]
                    if not len(j):
                        continue
                    hit = j[y[j] == pick[j]]
                    opposite = j[y[j] == 3 - pick[j]]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            cut=cut,
                            delta=delta,
                            n=len(j),
                            possible=len(np.unique(z["r"][s])),
                            forecast=v[j].mean(),
                            hits=len(hit),
                            quiet=(y[j] == 0).sum(),
                            opposite=len(opposite),
                            early=(lag[hit] >= 16).sum(),
                            lead=np.median(lag[hit]) if len(hit) else np.nan,
                        )
                    )
                    if scope == "all" and split == "strict" and cut == 0.4 and delta == 0.2:
                        for group in (
                            hit[(pick[hit] == 1) & (lag[hit] >= 16)],
                            hit[(pick[hit] == 2) & (lag[hit] >= 16)],
                            opposite,
                            j[y[j] == 0],
                        ):
                            for a in group[:2]:
                                k = s[a]
                                print(
                                    d.iloc[z["r"][k]][["demo", "round"]].tolist(),
                                    z["t"][k],
                                    z["w"][k],
                                    z["p"][k],
                                    prob[a, 1:3],
                                    y[a],
                                    lag[a],
                                    flush=True,
                                )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebondcall.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
