"""Chronological camera choices compared on the same scored series.
Changes in hit counts include changes in coverage. Resample whole series
including rounds without a call. Scores and the 50% cutoff stay fixed.
"""

import numpy as np
import pandas as pd
from gaplanes16 import calls
from history16 import OUT, load_forecasts


def stats(ix, p, g, hit, early, weights):
    def sums(ix, value):
        return weights @ np.bincount(g[ix], value[ix], minlength=16)

    n = sums(ix, np.ones(len(g)))
    count = sums(ix, hit)
    return dict(
        precision=count / n,
        correct=count,
        timely=sums(ix, early),
        calls=n,
        brier=sums(np.arange(len(g)), (hit - p) ** 2) / sums(np.arange(len(g)), np.ones(len(g))),
    )


def main():
    d = load_forecasts()[0]
    rnd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    groups = pd.factorize(d.series)[0]
    weights = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=5000)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"gaplanes-{split}-local.npz") as a:
            q = a["quiet_forward"]
            r, i, j = [a[k][q] for k in ("r", "i", "j")]
            models = dict(original=a["forward"][q])
        with np.load(OUT / f"gaplanehold-{split}-local.npz") as b:
            for k, v in dict(r=r, i=i, j=j).items():
                np.testing.assert_array_equal(b[k][b["quiet"]], v)
            for k in ("same", "gear", "static", "projected", "both"):
                models[k] = b[k][b["quiet"]]
        t = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
        tick = np.where(t > 0, t, 193).min(1)
        hit = tick <= 192
        early = hit & (tick >= 64)
        g = groups[r]
        rd = rnd[r]
        sec = d.seconds.to_numpy()[r]

        for k, p in models.items():
            ix = calls(rd, sec, p, np.ones(len(r), bool), 0.5)
            values = stats(ix, p, g, hit, early, weights)
            if k == "original":
                old = ix
                ref = values
            common, ia, ib = np.intersect1d(rd[old], rd[ix], return_indices=True)
            prev, now = old[ia], ix[ib]
            assert np.unique(rd[ix]).size == len(ix)
            record = dict(
                split=split,
                model=k,
                calls=len(ix),
                correct=hit[ix].sum(),
                timely=early[ix].sum(),
                precision=hit[ix].mean(),
                mean_score=p[ix].mean(),
                overlap_rounds=len(common),
                same_call=(prev == now).sum(),
                earlier=(sec[now] < sec[prev]).sum(),
                later=(sec[now] > sec[prev]).sum(),
                different_pair=((i[prev] != i[now]) | (j[prev] != j[now])).sum(),
                brier=((p - hit) ** 2).mean(),
            )
            for field, v in values.items():
                lo, hi = np.quantile(v - ref[field], [0.025, 0.975])
                record[field + "_change_low"] = lo
                record[field + "_change_high"] = hi
            rows.append(record)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplanecompare.csv", index=False)
    print(out.query("model in ['original','both']").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
