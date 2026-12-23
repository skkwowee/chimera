"""Chronological spectator calls, one per round across eligible kills.
Compare a minimum lead objective with predicting any qualifying trade."""

import numpy as np
import pandas as pd
from crocoitefeedclock16 import FILE as CLOCK
from crocoitefeedclock16 import GRID
from crocoitefeedscore16 import FILE, OUT, development, first, g, norm, pack, sample, snapshot


def main():
    z = sample()
    d = development()[0]
    n = len(z["r"])
    rows = []
    with np.load(FILE) as f, np.load(CLOCK) as c:
        banks = [snapshot(f, h) for h in (0, 16, 32)]
        for key in ("q", "w", "lag"):
            np.testing.assert_array_equal(c[key], banks[0][key])
        truth = np.vstack([pack(a, a["y"][:, 0], n) for a in banks])
        lag = np.vstack([pack(a, a["y"][:, 0] * a["lag"], n) for a in banks]).sum(1)
        tick = np.concatenate([z["t"] + h for h in (0, 16, 32)])
        r = np.tile(z["r"], 3)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            x = np.vstack([norm(pack(a, a[split + "_full"][:, 0], n)) for a in banks])
            fixed = x.copy()
            fixed[n:] = 0
            curve = c[split + "_full"]
            delayed = np.zeros_like(x)
            delayed[:n] = norm(pack(banks[0], curve[:, -1] - curve[:, np.searchsorted(GRID, 16)], n))
            for name, v in dict(all=x, fixed=fixed, delayed=delayed).items():
                key = v.max(1)
                pick = v.argmax(1)
                correct = truth[np.arange(len(r)), pick]
                for cut in (0.15, 0.25, 0.35, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
                    j = first(r, tick, key >= cut, key)
                    if not len(j):
                        continue
                    yes = j[correct[j] > 0]
                    useful = yes[lag[yes] > 16]
                    rows.append(
                        dict(
                            split=split,
                            design=name,
                            cut=cut,
                            n=len(j),
                            possible=len(np.unique(r)),
                            forecast=key[j].mean(),
                            hits=len(yes),
                            delayed=len(useful),
                            pair=truth[j].sum(),
                            lead=np.median(lag[yes]) if len(yes) else np.nan,
                            update=(j >= n).sum(),
                        )
                    )
                    if name == "all" and split == "strict" and cut == 0.5:
                        for group in (useful[useful >= n], j[(j >= n) & (correct[j] == 0)]):
                            for k in group[:2]:
                                u = k % n
                                print(
                                    d.iloc[r[k]][["demo", "round"]].tolist(),
                                    tick[k],
                                    tick[k] - z["t"][u],
                                    z["w"][u],
                                    z["p"][u],
                                    pick[k],
                                    key[k],
                                    lag[k],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitefeedalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
