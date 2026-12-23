"""Descriptive shot-to-response associations in 32-tick survivors.
Resample series, preserving nested rows, with no causal interpretation."""

import numpy as np
import pandas as pd
from crocoiteonairpair16 import OUT
from crocoiteonairreact16 import FILE, at, degrees, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        a, u, i, c, y = [f[k] for k in ("a", "u", "i", "c", "y")]
        n = len(a)
        r = z["r"][a]
        group = np.unique(d.series.to_numpy()[r], return_inverse=True)[1]
        size = group.max() + 1
        w = np.random.default_rng(714).multinomial(size, np.ones(size) / size, 4000)
        turn = f["turn"][:n] >= 12
        other = f["turn"][n:] >= 12
        safe = f["screened"]
        angle = degrees(at(z, 32))[a, u, i]
        win = d.win.to_numpy()[r].astype(bool) == (u < 5)
        dt = y[:n, 0] - y[:n, 3]
        outcomes = dict(
            reply=y[:n, 0], decoy=y[n:, 0], damage=y[:n, 1], death=y[:n, 3], balance=dt, win=win.astype(float)
        )
        for scope, mask in dict(
            all=a >= 0, screen=safe, not_aligned=safe & (angle >= 20), exclusive=safe & (turn != other)
        ).items():
            for name, v in outcomes.items():

                def rate(sel, v=v):
                    count = np.bincount(group[sel], minlength=size)
                    hits = np.bincount(group[sel], weights=v[sel], minlength=size)
                    draws = w @ count
                    return count.sum(), hits.sum() / count.sum(), (w @ hits) / np.where(draws, draws, np.nan)

                nt, p, pt = rate(mask & turn)
                no, o, ot = rate(mask & ~turn)
                low, high = np.nanquantile(pt - ot, [0.025, 0.975])
                rows.append(
                    dict(
                        scope=scope,
                        endpoint=name,
                        toward_n=nt,
                        control_n=no,
                        toward=p,
                        control=o,
                        gap=p - o,
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonairlink.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
