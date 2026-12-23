"""Compare the expected and observed return pattern by risk concentration.
Clip markers are printed locally, never committed as event data."""

import numpy as np
import pandas as pd
from crocoitecontestlocal16 import FILE as LOCAL
from crocoitecontestlocal16 import OUT, TEN, development, g, packed, read, sample
from crocoitecontestpool16 import FILE as POOL
from crocoitecontestscore16 import first, group


def main():
    z = sample()
    d = development()[0]
    a = read()
    s, h, u, i, path, who, killer, back = [a[k] for k in ("s", "h", "u", "i", "path", "who", "killer", "back")]
    r = z["r"][s]
    t = z["t"][s] + h
    trade = (path == 4) | (path == 6)
    duel = (np.arange(10) == i[:, None]) | (np.arange(10) == u[:, None])
    inpair = (killer == i) & (who == u) | (killer == u) & (who == i)
    rows = []
    with np.load(POOL) as f, np.load(LOCAL) as b, np.load(TEN) as ten:
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            p = f[key + "full"][:, 4] + f[key + "full"][:, 6]
            law = group(b[key + "dynamic"])
            original = group(b[key + "coupled"])
            risk = packed(ten["q"], ten["v"], ten[key + "full"][:, 0], len(s))
            share = (risk * duel).sum(1) / risk.sum(1).clip(1e-7)
            for mode, cut in (("trade", 0.2), ("both", 0.25), ("all", 0)):
                forecast = law[:, 3] if mode == "both" else p
                j = first(a, z, forecast, cut, h >= 0)
                for scope, mask in dict(
                    all=h >= 0, focused=share >= 0.8, spread=share < 0.6, middle=(share >= 0.6) & (share < 0.8)
                ).items():
                    v = j[mask[j]]
                    if not len(v):
                        continue
                    good = v[trade[v]]
                    rows.append(
                        dict(
                            split=split,
                            design=mode,
                            scope=scope,
                            n=len(v),
                            expected=p[v].mean(),
                            trades=len(good),
                            duel=inpair[good].sum(),
                            both=(a["cell"][v] == 3).sum(),
                            dynamic=law[v, 3].mean(),
                            constant=original[v, 3].mean(),
                            lead=np.median(a["first"][good]) if len(good) else np.nan,
                            reply=np.median(a["reply"][good]) if len(good) else np.nan,
                        )
                    )
                if split == "strict" and mode == "trade":
                    for picks in (
                        j[trade[j] & inpair[j] & (a["first"][j] >= 16)],
                        j[trade[j] & ~inpair[j]],
                        j[(path[j] == 0)],
                        j[~trade[j] & (a["cell"][j] == 3)],
                    ):
                        for k in picks[:2]:
                            print(
                                d.iloc[r[k]][["demo", "round"]].tolist(),
                                t[k],
                                i[k],
                                u[k],
                                p[k],
                                path[k],
                                a["first"][k],
                                who[k],
                                killer[k],
                                a["reply"][k],
                                back[k],
                                share[k],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitecontestfilm.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
