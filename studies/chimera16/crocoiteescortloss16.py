"""Held C4 risk, including all carriers in recovery denominators."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteescortguard16 import FILE
from crocoitepurserisk16 import development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        u, y, w, lag = [f[k] for k in ("u", "y", "w", "lag")]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        tick = z["t"][u]
        plan = units(
            dict(r=ids), r, dict(all=u >= 0, many=f["many"], outside=f["early"], screen=~z["view"][u, 3, w].any(1))
        )
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            score(
                rows,
                d,
                plan,
                split,
                "guard",
                {k: (v - y) ** 2 for k, v in pred.items()},
                ["fatal", "quick", "unanswered", "own", "plant", "win"],
                "pressure",
            )
            v = pred["pressure"][:, 0]
            for cut in (0.15, 0.25, 0.35, 0.5):
                j = np.flatnonzero(v >= cut)
                if not len(j):
                    continue
                j = j[np.lexsort((-v[j], tick[j], r[j]))]
                group = j[np.unique(r[j], return_index=True)[1]]
                hit = group[y[group, 0] > 0]
                miss = group[y[group, 0] == 0]
                rows.append(
                    dict(
                        panel="call",
                        scope="all",
                        split=split,
                        design="pressure",
                        cut=cut,
                        n=len(group),
                        hits=len(hit),
                        forecast=v[group].mean(),
                        lead=np.median(lag[hit]),
                        early=(lag[hit] >= 32).sum(),
                        possible=len(ids),
                        quick=y[hit, 1].sum(),
                    )
                )
                if split == "strict" and cut == 0.35:
                    for sel in (hit[lag[hit] >= 32], miss):
                        for j in sel[:2]:
                            print(d.iloc[ids[r[j]]][["demo", "round"]].tolist(), tick[j], w[j], v[j], lag[j], y[j, :3])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescortloss.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
