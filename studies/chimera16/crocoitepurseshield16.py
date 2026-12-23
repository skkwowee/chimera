"""Evaluate per-victim models. Flag alerts for the first forecast
per round, including misses and warning time before the death."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitepursecover16 import FILE, development, labels, sample
from crocoitepurserisk16 import FILE as RISK


def main():
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    rows = []
    with np.load(FILE) as f, np.load(RISK) as b:
        q, w, s, y = [f[k] for k in ("q", "w", "s", "y")]
        np.testing.assert_array_equal(q, b["q"])
        u = s[q]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        tick = z["t"][u]
        role = z["p"][u] == w
        exposed = z["view"][u, 3, :, w].any(1)
        smoke = z["veil"][u, 3, :, w].any(1)
        plan = units(dict(r=ids), r, dict(all=u >= 0, killer=role, other=~role, screen=~exposed, smoke=smoke))
        lag = np.where(y[:, 1] > 0, a["lag"][q], np.where(y[:, 2] > 0, a["nxt"][q], 999))
        assert ((lag < 999) == (y[:, 0] > 0)).all()
        for split in ("strict", "teams", "maps"):
            pred = {k[len(split) + 1 :]: f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            pred["prior"] = b[split + "_full"]
            score(
                rows,
                d,
                plan,
                split,
                "risk",
                {k: (v - y) ** 2 for k, v in pred.items()},
                ["either", "first", "second", "fast"],
                "full",
            )
            v = pred["full"][:, 0]
            for cut in (0.25, 0.35, 0.45, 0.55, 0.65):
                j = np.flatnonzero(v >= cut)
                if not len(j):
                    continue
                j = j[np.lexsort((w[j], -v[j], tick[j], r[j]))]
                g = j[np.unique(r[j], return_index=True)[1]]
                hit = g[lag[g] < 999]
                miss = g[lag[g] == 999]
                rows.append(
                    dict(
                        panel="alert",
                        scope="all",
                        split=split,
                        design="full",
                        cut=cut,
                        n=len(g),
                        hits=len(hit),
                        forecast=v[g].mean(),
                        lead=np.median(lag[hit]),
                        early=(lag[hit] >= 32).sum(),
                        possible=len(ids),
                    )
                )
                if split == "strict" and cut == 0.45:
                    for group in (hit[lag[hit] >= 32], miss):
                        for j in group[:2]:
                            print(d.iloc[ids[r[j]]][["demo", "round"]].tolist(), tick[j], w[j], v[j], lag[j], role[j])
    pd.DataFrame(rows).to_csv(OUT / "crocoitepurseshield.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
