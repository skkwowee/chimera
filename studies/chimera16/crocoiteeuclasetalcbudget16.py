"""Equal expected alert budgets via analytic uniform thinning. Bootstrap paired series."""

import numpy as np
import pandas as pd
from crocoiteeuclasetalcalerts16 import OUT, PANELS, SPLITS, cache, calls, load, path, previous


def calc(x):
    n, valid, hit, late, seconds = np.moveaxis(x, -1, 0)
    return np.stack([valid / n, hit / valid, late / valid, seconds / valid, (4 * hit - valid) / (3 * n)], -1)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    edges = previous(d, ids)
    names, series = np.unique(d.iloc[ids].series, return_inverse=True)
    n = len(names)
    weights = np.random.default_rng(173).multinomial(n, np.full(n, 1 / n), size=3000)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(cache("forecast")) as f:
        for split in SPLITS:
            for h, m in PANELS:
                rounds = np.unique(r[a[str(h) + "_valid"]])
                total = np.bincount(series[rounds], minlength=n)
                for role in ("any", "return"):
                    vals = {}
                    for name, u, w, hit, _p in calls(a, b, z, r, edges, f, split, h, m, role):
                        late = a["y"][u, w[u]] & ~hit[u]
                        x = np.stack([np.ones(len(u)), hit[u], late, hit[u] * (a["lag"][u] - h) / 64], 1)
                        data = np.zeros((n, 5))
                        data[:, 0] = total
                        np.add.at(data[:, 1:], series[r[u]], x)
                        if len(u) < 80:
                            continue
                        vals[name] = (calc(data.sum(0)), calc(weights @ data))
                    for ref in ("prior_raw_fixed", "dosemotion_raw_fixed"):
                        for tag, (base, samples) in vals.items():
                            if ref == tag:
                                continue
                            low, high = np.quantile(samples - vals[ref][1], [0.025, 0.975], axis=0)
                            for j, metric in enumerate(("coverage", "precision", "late", "lead_per_call", "utility")):
                                rows.append(
                                    dict(
                                        panel=f"{role}_{h}_{m}",
                                        split=split,
                                        design=tag + "_vs_" + ref,
                                        endpoint=metric,
                                        one=base[j],
                                        two=vals[ref][0][j],
                                        difference=base[j] - vals[ref][0][j],
                                        series_low=low[j],
                                        series_high=high[j],
                                    )
                                )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalcbudget.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
