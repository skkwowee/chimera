"""Round-balanced scores on personal histories. Visibility strata are
retrospective audit slices only."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteglancenet16 import FILE, development, g, sample

NAMES = ["contact", "quick", "give", "take", "kill", "death", "dead"]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        y, u, w, p, lag, age, screen, trade = [f[k] for k in ("y", "u", "w", "p", "lag", "own_lag", "screen", "trade")]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        tick = z["t"][u]
        plan = units(
            dict(r=ids),
            r,
            dict(
                all=u >= 0,
                screen=screen,
                clear=~screen,
                recent=age <= 64,
                old=age > 64,
                trade=trade,
                other=~trade & ~f["winner"],
                screenold=screen & (age > 64),
                smoke=f["smoke"],
                flash=f["blind"],
            ),
        )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {key[len(split) + 1 :]: f[key].astype(float) for key in f.files if key.startswith(split + "_")}
            loss = {k: (v - y) ** 2 for k, v in pred.items()}
            score(rows, d, {"all": plan["all"]}, split, "total", loss, NAMES, "nav")
            score(
                rows,
                d,
                plan,
                split,
                "focus",
                {k: v[:, [0, 4, 6]] for k, v in loss.items() if k in ("aim", "route", "past", "nav")},
                ["contact", "kill", "dead"],
                "nav",
            )
            for mode in ("nav", "age"):
                v = pred[mode][:, 0]
                for cut in (0.35, 0.55, 0.7, 0.8):
                    j = np.flatnonzero(v >= cut)
                    if not len(j):
                        continue
                    j = j[np.lexsort((p[j], w[j], -v[j], tick[j], r[j]))]
                    group = j[np.unique(r[j], return_index=True)[1]]
                    hit = group[lag[group] < 999]
                    miss = group[lag[group] == 999]
                    rows.append(
                        dict(
                            panel="call",
                            scope="all",
                            split=split,
                            design=mode,
                            cut=cut,
                            n=len(group),
                            hits=len(hit),
                            forecast=v[group].mean(),
                            lead=np.median(lag[hit]) if len(hit) else np.nan,
                            early=(lag[hit] >= 32).sum(),
                            possible=len(ids),
                        )
                    )
                    if split == "strict" and cut == 0.55 and mode == "nav":
                        for sel in (hit[lag[hit] >= 32], miss):
                            for a in sel[:2]:
                                print(
                                    mode,
                                    d.iloc[ids[r[a]]][["demo", "round"]].tolist(),
                                    tick[a],
                                    w[a],
                                    p[a],
                                    v[a],
                                    age[a],
                                    lag[a],
                                    screen[a],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteglancescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
