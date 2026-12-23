"""Evaluate refreshed personal-sight models at fixed landmarks."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteglancerefresh16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        for h in (0, 32):
            a = {k[len(str(h)) + 1 :]: f[k] for k in f.files if k.startswith(str(h) + "_")}
            u, y, seen, trade, lag = [a[k] for k in ("u", "y", "seen", "trade", "lag")]
            ids, r = np.unique(z["r"][u], return_inverse=True)
            plan = units(
                dict(r=ids),
                r,
                dict(all=u >= 0, seen=seen, lost=~seen, trade=trade, fresh=~a["previous"], no_update=~a["any"]),
            )
            for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                pred = {key[len(split) + 1 :]: a[key].astype(float) for key in a if key.startswith(split + "_")}
                loss = {k: (v - y) ** 2 for k, v in pred.items()}
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "feed" + str(h),
                    loss,
                    ["contact", "fast", "lead", "give", "take", "kill", "death", "dead"],
                    "visual",
                )
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "audit" + str(h),
                    {k: v[:, [0, 2, 5]] for k, v in loss.items() if k in ("self", "visual", "enemy")},
                    ["contact", "lead", "kill"],
                    "visual",
                )
                for j in (0, 2):
                    v = pred["visual"][:, j]
                    for cut in (0.55, 0.7, 0.8) if j == 0 else (0.25, 0.3, 0.35):
                        idx = np.flatnonzero(v >= cut)
                        if not len(idx):
                            continue
                        tick = z["t"][u] + h
                        idx = idx[np.lexsort((idx, -v[idx], tick[idx], r[idx]))]
                        group = idx[np.unique(r[idx], return_index=True)[1]]
                        hit = group[y[group, j] == 1]
                        rows.append(
                            dict(
                                panel="call" + str(h),
                                scope="all",
                                split=split,
                                design="visual",
                                endpoint=["contact", "fast", "lead"][j],
                                cut=cut,
                                n=len(group),
                                hits=len(hit),
                                forecast=v[group].mean(),
                                lead=np.median(lag[hit]),
                                early=(lag[group] < 32).sum(),
                                possible=len(ids),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteglanceupdate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
