"""Prehnite. Compare immediate gun deaths to rebuilt Dioptase fine timing.

Test the first eight and twenty-four ticks on every living slot, without
conditioning on a future gunfight. On strict development, also compare
training explicitly for HP difference to learning it from ten marginal
wound probabilities. Paired series intervals at fixed forecasts.
"""

import numpy as np
import pandas as pd
from prehnitebase16 import path as base
from prehnitescore16 import OUT, SPLIT, TEST, boot, data, path, price, read, record, risks, scopes


def times(z, p):
    live = z["t"]["live"]
    y = z["time"][:, :, :, :2].sum(2)
    burst = p["burst"]
    assert np.all(burst.sum(2) <= p["death"] + 1.0e-6)
    assert not burst[~live].any()
    d = burst - y

    def avg(x):
        return (x * live).sum(1) / live.sum(1)

    return dict(first8=avg(d[:, :, 0] ** 2), first24=avg(d.sum(2) ** 2), interval=avg((d**2).sum(2) + d.sum(2) ** 2))


def main():
    z = data()
    masks = scopes(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        p = read(z, s, "race", path)
        a = read(z, s, "factor", base)
        q = times(z, p)
        record(rows, s, "race", "factor", q, times(z, a), masks, stats)
        if s == "strict":
            for k in TEST:
                b = read(z, s, k, path)
                record(rows, s, "race", k, q, times(z, b), masks, stats)
            f = read(z, s, "balance", base)
            table = price(z, s)[0]
            for k, g in [("factor", a), ("race", p)]:
                x = {**risks(z, f, table), **times(z, f)}
                y = {**risks(z, g, table), **times(z, g)}
                record(rows, s, "balance", k, x, y, masks, stats)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prehniteburst.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='first8'").to_string(index=False))


if __name__ == "__main__":
    main()
