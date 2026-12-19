"""Descriptive map influence on equal-series clock shift, scored development only.

Omissions use original scoring weights renormalized on retained windows.
Also recompute equal-series/equal-round weights as a sensitivity check.
No refits. Rank maps by contribution to overall Brier gain.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    maps = d["map"].to_numpy()
    baseline = pd.read_csv(OUT / "clockweights.csv")
    rows = []
    for split in ("teams", "maps"):
        clock = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        with np.load(OUT / f"clockweights-{split}-local.npz") as z:
            p = np.clip(clock + 0.5 * (z["series"][1] - z["window"][1]), 0, 1)
        gain = (clock - y) ** 2 - (p - y) ** 2
        ll = np.log(np.where(y, p, 1 - p).clip(1e-7, 1)) - np.log(np.where(y, clock, 1 - clock).clip(1e-7, 1))
        ref = baseline.query("split==@split and fit=='series' and mode=='shift'").iloc[0]
        np.testing.assert_allclose([w @ gain, w @ ((p - y) ** 2)], [ref.gain, ref.brier], rtol=0, atol=1e-10)
        contrib = pd.Series(w * gain).groupby(maps).sum().sort_values(ascending=False)
        subsets = [("all", "all", np.ones(len(d), bool))]
        for m in contrib.index:
            subsets.extend([("only", m, maps == m), ("omit", m, maps != m)])
        for n in (2, 3):
            top = contrib.index[:n]
            subsets.append(("omit_best", "+".join(top), ~np.isin(maps, top)))
        for scope, name, keep in subsets:
            f = d[keep]
            mass = w[keep].sum()
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    maps=name,
                    series=f.series.nunique(),
                    rounds=len(f.drop_duplicates(["series", "demo", "round"])),
                    windows=len(f),
                    mass=mass,
                    contribution=w[keep] @ gain[keep],
                    gain=np.average(gain[keep], weights=w[keep]),
                    reweighted_gain=weights(f) @ gain[keep],
                    logloss_gain=np.average(ll[keep], weights=w[keep]),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "weightrange.csv", index=False)


if __name__ == "__main__":
    main()
