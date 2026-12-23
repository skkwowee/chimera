"""Offline spectator alerts at +32. Pick first qualifying clock,
then top probability and fixed slot order. Quantify actual lead to
events, without requiring survival or future contact to select a call."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoiteflashten16 import k
from crocoitefrontten16 import FILE, OUT, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, i, j, q, w, y, view = [f[key] for key in ("s", "i", "j", "q", "w", "y", "view")]
        ss = s[q]
        log = k.events()
        clock = (100 * z["r"][ss].astype(np.int64) + w) * 10**7 + z["t"][ss]
        end = np.minimum(128, np.minimum(z["remaining"][ss], z["plant"][ss] - z["t"][ss] - 1))

        def lag(key):
            event = np.r_[log[key], 10**18]
            delay = event[np.searchsorted(event, clock + 32, "right")] - clock
            return np.where(delay <= end, delay - 32, 999)

        dead = lag("dead")
        hurt = np.minimum(lag("give"), lag("take"))
        np.testing.assert_array_equal(dead < 999, y[:, 0])
        np.testing.assert_array_equal(hurt < 999, y[:, 8])
        outside = (w != i[q]) & (w != j[q])
        blocked = ~view[q, w].any(1)
        scopes = dict(all=q >= 0, others=outside, hidden=outside & blocked)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("full", "none", "reverse"):
                pred = f[split + "_" + mode]
                for scope, mask in scopes.items():
                    possible = len(np.unique(z["r"][ss[mask]]))
                    for name, col, delay in (("dead", 0, dead), ("involved", 8, hurt)):
                        prob = pred[:, col]
                        for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                            sel = first(z, ss, 32, w, prob, mask, cut)
                            if not len(sel):
                                continue
                            good = sel[delay[sel] < 999]
                            miss = sel[delay[sel] == 999]
                            rows.append(
                                dict(
                                    split=split,
                                    scope=scope,
                                    design=mode,
                                    endpoint=name,
                                    cut=cut,
                                    n=len(sel),
                                    possible=possible,
                                    hits=len(good),
                                    forecast=prob[sel].mean(),
                                    observed=len(good) / len(sel),
                                    lead=np.median(delay[good]) if len(good) else np.nan,
                                    lead16=(delay[good] >= 16).sum(),
                                    lead32=(delay[good] >= 32).sum(),
                                    deaths=y[sel, 0].sum(),
                                    dealt=y[sel, 3].sum(),
                                    took=y[sel, 4].sum(),
                                    trade=y[sel, 6].sum(),
                                    traded=y[sel, 7].sum(),
                                    quiet=(y[miss, 5] == 0).sum(),
                                )
                            )
                            if (
                                mode == "full"
                                and split == "strict"
                                and scope == "hidden"
                                and name == "involved"
                                and cut == 0.5
                            ):
                                for group in (good[y[good, 3] > 0], good[y[good, 0] > 0], miss):
                                    for a in group[:2]:
                                        print(
                                            d.iloc[z["r"][ss[a]]][["demo", "round"]].tolist(),
                                            z["t"][ss[a]] + 32,
                                            w[a],
                                            i[q[a]],
                                            j[q[a]],
                                            prob[a],
                                            hurt[a],
                                            dead[a],
                                            y[a].astype(int),
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitefrontalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
