"""Which global summaries improve the timely pair model?
Refit count, nearest danger, max and sum variants on identical folds.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapdual16 import design
from gaptree16 import trees
from history16 import OUT, folds, load_forecasts


def main(variant=None):
    d, r, e, i, j, models, delay, _, shot = design()
    x = models["forward"].astype(np.float32)
    start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
    peak = np.maximum.reduceat(x, start, axis=0)
    total = np.add.reduceat(x, start, axis=0)
    nt = np.add.reduceat(np.r_[True, (e[1:] != e[:-1]) | (i[1:] != i[:-1])], start)
    nc = np.bincount(e) // nt
    assert (nt * nc == np.bincount(e)).all() and min(nt.min(), nc.min()) >= 2 and max(nt.max(), nc.max()) <= 5
    counts = np.c_[np.minimum(nt, nc), np.maximum(nt, nc)]
    # Focus on strongest distance similarity, aim weighted by distance,
    # potential vision and aim along either projected ray.
    danger = peak[:, [0, 16, 13, 24, 27]]
    extras = dict(count=counts, danger=danger, peak=peak, total=total)
    profile = "gappool"
    refs = ("forward", "pooled", "danger")
    if variant is not None:
        extras = variant(d, r, x, start, total, counts)
        profile = "gapphase"
        refs = ("forward", "count", "phase", "total")
    use = r < len(load_forecasts()[0])
    test = use[e]
    frame = d.iloc[r[use]]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    group = pd.factorize(frame.series)[0][e[test]]
    n = group.max() + 1
    w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    y = (delay <= 192) & (shot[e] >= 32)
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"gapcontext-{split}-local.npz")
        prev = np.load(OUT / f"gaptimely-{split}-local.npz")
        for key, v in dict(r=r[use], e=e[test], i=i[test], j=j[test]).items():
            np.testing.assert_array_equal(prev[key], v)
        np.testing.assert_array_equal(old["forward"], prev["forward"])
        pred = {k: old[k] for k in ("forward", "pooled")}
        if variant is not None:
            bank = np.load(OUT / f"gappool-{split}-local.npz")
            np.testing.assert_array_equal(bank["forward"], pred["forward"])
            pred.update({k: bank[k] for k in ("count", "total")})
        for key, extra in extras.items():
            f = np.c_[x, extra[e].astype(np.float32)]
            p = np.full(len(e), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                a, b = np.isin(r, tr)[e], np.isin(r, te)[e]
                if not b.any():
                    continue
                assert not set(d.series.iloc[r[e[a]]]) & set(d.series.iloc[r[e[b]]])
                assert np.isnan(p[b]).all()
                p[b] = trees(f, y, a, b)
            assert np.isfinite(p[test]).all()
            pred[key] = p[test]
            print(split, key, flush=True)
        np.savez(OUT / f"{profile}-{split}-local.npz", **pred)
        for key, p in pred.items():
            err = (p - y[test]) ** 2
            idx = np.lexsort((j[test], i[test], -p, e[test]))[start[use]]
            assert np.array_equal(e[test][idx], np.arange(len(frame)))
            calls = choose(rd, frame.seconds.to_numpy(), p[idx] >= 0.2)
            pick = idx[calls]
            for ref in refs:
                diff = (pred[ref] - y[test]) ** 2 - err
                boot = w @ np.bincount(group, diff) / (w @ np.bincount(group))
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        ref=ref,
                        brier=err.mean(),
                        gain=diff.mean(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                        calls=len(pick),
                        correct=y[test][pick].sum(),
                        one_second=(y[test][pick] & (shot[use][calls] >= 64)).sum(),
                        precision=y[test][pick].mean(),
                        score=p[pick].mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{profile}.csv", index=False)
    print(df.query("ref=='forward'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
