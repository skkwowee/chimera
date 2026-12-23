"""Re-rank whole series draws. Fixed forecasts and fixed absolute
budget with repeated copies of an opening allowed when resampled."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitekyaniteearly16 import FILE as EARLY
from crocoitekyaniteearly16 import development, sample


def draws(z, d, s):
    series = d.iloc[z["r"][s]].groupby("series").ngroup().to_numpy()
    n = series.max() + 1
    rng = np.random.default_rng(673)
    weights = rng.multinomial(n, np.ones(n) / n, size=3000)
    return np.vstack([np.ones(n, dtype=int), weights])[:, series].astype(np.int16)


def rank(w, p, y, budget):
    i = np.arange(len(p))
    j = p.argmax(1)
    pred = p[i, j]
    order = np.argsort(-pred, kind="stable")
    cut = min(len(order), budget * 4)
    while cut < len(order) and w[:, order[:cut]].sum(1).min() < budget:
        cut = min(len(order), cut * 2)
    order = order[:cut]
    cum = np.cumsum(w[:, order], axis=1, dtype=np.int32).clip(max=budget)
    assert (cum[:, -1] == budget).all()
    weight = np.diff(cum, axis=1, prepend=0)
    hit = y[i, j]
    total = weight @ hit[order]
    return total, pred[order[:budget]].mean(), order[:budget], j


def compare(rows, w, split, scope, y, models, ref, budgets=(50, 100, 200)):
    for budget in budgets:
        a = rank(w, models[ref], y, budget)[0]
        for name, p in models.items():
            b, mean, _, _ = rank(w, p, y, budget)
            delta = a - b
            low, high = np.quantile(delta[1:], [0.025, 0.975])
            lo, hi = np.quantile(b[1:], [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    budget=budget,
                    design=name,
                    reference=ref,
                    correct=b[0],
                    forecast=mean,
                    correct_low=lo,
                    correct_high=hi,
                    gain=delta[0],
                    low=low,
                    high=high,
                )
            )


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(EARLY) as a:
        w = draws(z, d, a["s"])
        for split in ("strict", "teams", "maps"):
            for mode in ("short", "long"):
                p = a[split + "_" + mode]
                compare(rows, w, split, mode, a[mode][:, :, 1], dict(lead=p[:, :, 1], any=p.sum(2)), "lead")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseboots.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
