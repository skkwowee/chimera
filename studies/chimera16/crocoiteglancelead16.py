"""Round-balanced scores on personal histories. Visibility strata are
retrospective audit slices only."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteglancedelay16 import FILE, development, g, sample
from crocoiteglancenet16 import FILE as OLD

NAMES = ["fast", "lead", "second", "contact", "kill", "death", "dead"]


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(OLD) as b:
        y, u, w, p, lag, age, screen, trade = [b[k] for k in ("y", "u", "w", "p", "lag", "own_lag", "screen", "trade")]
        y = f["y"]
        np.testing.assert_array_equal(f["u"], u)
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
                other=~trade & ~b["winner"],
                screenold=screen & (age > 64),
                smoke=b["smoke"],
                flash=b["blind"],
            ),
        )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {key[len(split) + 1 :]: f[key].astype(float) for key in f.files if key.startswith(split + "_")}
            loss = {k: (v - y) ** 2 for k, v in pred.items()}
            score(rows, d, {"all": plan["all"]}, split, "total", loss, NAMES, "aim")
            score(
                rows,
                d,
                plan,
                split,
                "focus",
                {k: v[:, [1, 0, 6]] for k, v in loss.items() if k in ("aim", "enemy", "turn", "age")},
                ["lead", "fast", "dead"],
                "aim",
            )
            for mode in ("aim", "age"):
                v = pred[mode][:, 1]
                for cut in (0.2, 0.25, 0.3, 0.35, 0.4):
                    j = np.flatnonzero(v >= cut)
                    if not len(j):
                        continue
                    j = j[np.lexsort((p[j], w[j], -v[j], tick[j], r[j]))]
                    group = j[np.unique(r[j], return_index=True)[1]]
                    hit = group[y[group, 1] == 1]
                    miss = group[y[group, 1] == 0]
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
                            early=(lag[group] < 32).sum(),
                            possible=len(ids),
                        )
                    )
                    if split == "strict" and cut == 0.3 and mode == "aim":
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteglancelead.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
