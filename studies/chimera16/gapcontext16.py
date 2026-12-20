"""Compare nearby competing pairs with other fights and pooled context.
Shared pairs contain one named player. Disjoint pairs contain neither.
All features are measured before the 32-tick quiet period being predicted.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapdual16 import design
from gaptree16 import trees
from history16 import OUT, folds, load_forecasts


def rivals(x, e, i, j):
    # Max distance similarity, mutual aim, visibility and projected sight.
    v = x[:, [0, 5, 13, 14, 16, 23, 25, 26, 28]]
    cells = np.zeros((e.max() + 1, 5, 5, v.shape[1]), dtype=np.float32)
    cells[e, i, j - 5] = v
    shared = np.zeros_like(v)
    remote = np.zeros_like(v)
    for a in range(5):
        for b in range(5):
            if a == b == 0:
                continue
            block = remote if a and b else shared
            np.maximum(block, cells[e, (i + a) % 5, (j + b) % 5], out=block)
    return shared, remote


def main():
    d, r, e, i, j, models, delay, _, shot = design()
    x = models["forward"].astype(np.float32)
    shared, remote = rivals(x, e, i, j)
    start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
    pooled = np.c_[np.maximum.reduceat(x, start, axis=0), np.add.reduceat(x, start, axis=0)]
    xs = dict(shared=np.c_[x, shared], remote=np.c_[x, remote], pooled=np.c_[x, pooled[e]])
    use = r < len(load_forecasts()[0])
    assert np.array_equal(use, np.arange(len(r)) < 8854)
    test = use[e]
    frame = d.iloc[r[use]]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    group = pd.factorize(frame.series)[0][e[test]]
    n = group.max() + 1
    w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    hit = delay <= 192
    safe = shot[e] >= 32
    y = hit & safe
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"gaptimely-{split}-local.npz")
        for key, v in dict(r=r[use], e=e[test], i=i[test], j=j[test]).items():
            np.testing.assert_array_equal(old[key], v)
        pred = {k: np.full(len(e), np.nan) for k in (*xs, "pair_factor", "forward", "factor")}
        for k in ("forward", "factor"):
            pred[k][test] = old[k]
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr)[e], np.isin(r, te)[e]
            if not b.any():
                continue
            assert not set(d.series.iloc[r[e[a]]]) & set(d.series.iloc[r[e[b]]])
            assert np.isnan(pred["shared"][b]).all()
            for key, f in xs.items():
                pred[key][b] = trees(f, y, a, b)
            pred["pair_factor"][b] = trees(x, safe, a, b) * trees(models["forward"], hit, a & safe, b)
        np.savez(OUT / f"gapcontext-{split}-local.npz", **{k: p[test] for k, p in pred.items()})
        for key, p in pred.items():
            assert np.isfinite(p[test]).all()
            err = (p[test] - y[test]) ** 2
            idx = np.lexsort((j, i, -p, e))[start[use]]
            assert np.array_equal(e[idx], np.arange(len(frame)))
            calls = choose(rd, frame.seconds.to_numpy(), p[idx] >= 0.2)
            q = idx[calls]
            for ref in ("forward", "factor", "remote"):
                diff = (pred[ref][test] - y[test]) ** 2 - err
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
                        calls=len(q),
                        correct=y[q].sum(),
                        late=(hit[q] & ~safe[q]).sum(),
                        one_second=(hit[q] & (shot[calls] >= 64)).sum(),
                        precision=y[q].mean(),
                        score=p[q].mean(),
                    )
                )
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapcontext.csv", index=False)
    print(df.query("ref=='forward'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
