"""Paired series bootstrap with re-estimated common coverage thresholds."""

import numpy as np
import pandas as pd
from crocoiteeuclasetalcnet16 import OUT, SPLITS, cache, load, path


def profile(z, s, r, keep, p, y, late, series, n):
    slot = p.argmax(1)
    v = p[np.arange(len(p)), slot]
    ix = np.flatnonzero(keep)
    # As the cutoff decreases, replace a round's previous crossing only if earlier.
    order = ix[np.lexsort((s[ix], -v[ix]))]
    old = {}
    changes = []
    prev = np.zeros((3, n))
    for j in order:
        k = r[j]
        time = z["t"][s[j]]
        before = old.get(k)
        if before is not None and time >= before[0]:
            continue
        after = np.array([1, y[j, slot[j]], late[j, slot[j]]], float)
        prev[:, series[k]] += after - (before[1] if before is not None else 0)
        old[k] = (time, after)
        if before is None:
            changes.append(prev.copy())
    result = np.array(changes)
    np.testing.assert_array_equal(result[:, 0].sum(1), np.arange(1, len(changes) + 1))
    return result


def evaluate(profiles, weights, budget):
    total = weights @ profiles[-1, 0]
    target = total * (budget / len(profiles))
    lo = np.full(len(weights), -1)
    hi = np.full(len(weights), len(profiles) - 1)
    while np.max(hi - lo) > 1:
        mid = (hi + lo) // 2
        reached = (weights * profiles[mid, 0]).sum(1) >= target
        lo = np.where(reached, lo, mid)
        hi = np.where(reached, mid, hi)
    # Whole-series replication can overshoot by a few copies. Report realized precision.
    v = (weights[:, None, :] * profiles[hi]).sum(2)
    return v[:, 1:] / v[:, :1]


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    names, series = np.unique(d.iloc[ids].series, return_inverse=True)
    n = len(names)
    weights = np.vstack([np.ones(n), np.random.default_rng(73).multinomial(n, np.full(n, 1 / n), 3000)])
    rows = []
    with np.load(path("data")) as g:
        a = dict(g)
    keep = a["32_valid"] & a["ok"]
    y = a["y"] & (a["lag"] >= 48)[:, None]
    late = a["y"] & ~y
    with np.load(cache("forecast")) as f:
        for split in SPLITS:
            curves = {
                tag: profile(z, s, r, keep, f[f"{split}_32_16_{tag}"][:, 1], y, late, series, n)
                for tag in ("prior", "dosemotion", "sable", "wrong", "response")
            }
            for budget in (200, 400, 700, 900):
                values = {tag: evaluate(prof, weights, budget) for tag, prof in curves.items()}
                for key, v in values.items():
                    if key == "dosemotion":
                        continue
                    diff = values["dosemotion"] - v
                    lo, hi = np.quantile(diff[1:], [0.025, 0.975], axis=0)
                    for j, metric in enumerate(("precision", "late")):
                        rows.append(
                            dict(
                                panel=str(budget),
                                split=split,
                                design="dosemotion_vs_" + key,
                                endpoint=metric,
                                one=values["dosemotion"][0, j],
                                two=v[0, j],
                                difference=diff[0, j],
                                series_low=lo[j],
                                series_high=hi[j],
                            )
                        )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalccurve.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
