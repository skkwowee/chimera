"""Predict pair damage with at least 32 ticks before the next global shot.
Compare direct classification to multiplying the chance of no early shot
by damage risk given that condition. Never select test rows using outcomes.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapdual16 import design
from gaptree16 import trees
from history16 import OUT, folds, load_forecasts


def main():
    d, r, e, i, j, models, delay, both, shot = design()
    hit = delay <= 192
    early = shot[e] < 32
    assert (shot[e[hit]] <= delay[hit]).all()
    y = hit & ~early
    test = r < len(load_forecasts()[0])
    use = test[e]
    frame = d.iloc[r[test]]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = frame.seconds.to_numpy()
    series = pd.factorize(frame.series)[0]
    n = series.max() + 1
    w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
    assert np.array_equal(test, np.arange(len(r)) < 8854)
    # Early discharge anywhere is a window outcome. Pool both top and total threat.
    x = models["forward"]
    pooled = np.c_[np.maximum.reduceat(x, start, axis=0), np.add.reduceat(x, start, axis=0)]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplatent-{split}-local.npz")
        fixed = np.searchsorted(r, z["r"])
        np.testing.assert_array_equal(r[fixed], z["r"])
        old = np.load(OUT / f"gaptree-{split}-local.npz")
        for key, v in dict(r=r[test], e=e[use], i=i[use], j=j[use]).items():
            np.testing.assert_array_equal(v, old[key])
        pred = {k: np.full(len(e), np.nan) for k in (*models, "factor", "damage")}
        pred["damage"][use] = old["forward"]
        for _, _, tr, te in folds(d, split == "maps"):
            train, check = np.isin(r, tr), np.isin(r, te)
            a, b = train[e], check[e]
            if not b.any():
                continue
            assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[check]])
            assert np.isnan(pred["state"][b]).all()
            for key, f in models.items():
                pred[key][b] = trees(f, y, a, b)
            safe = np.full(len(r), np.nan)
            safe[check] = trees(pooled, shot >= 32, train, check)
            pred["factor"][b] = safe[e[b]] * trees(x, hit, a & ~early, b)
        np.savez(
            OUT / f"gaptimely-{split}-local.npz",
            r=r[test],
            e=e[use],
            i=i[use],
            j=j[use],
            **{k: p[use] for k, p in pred.items()},
        )
        group = series[e[use]]
        for key, p in pred.items():
            assert np.isfinite(p[use]).all()
            err = (p[use] - y[use]) ** 2
            diff = (pred["state"][use] - y[use]) ** 2 - err
            gain = w @ np.bincount(group, diff) / (w @ np.bincount(group))
            idx = np.lexsort((j, i, -p, e))[start[test]]
            assert np.array_equal(e[idx], np.arange(len(frame)))
            for level in (0, 0.1, 0.15, 0.2, 0.25, 0.3):
                calls = fixed if not level else choose(rd, sec, p[idx] >= level)
                if not len(calls):
                    continue
                pick = idx[calls]
                good = pick[y[pick]]
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        policy="fixed" if not level else str(level),
                        brier=err.mean(),
                        gain=diff.mean(),
                        low=np.quantile(gain, 0.025),
                        high=np.quantile(gain, 0.975),
                        calls=len(pick),
                        coverage=len(pick) / len(np.unique(rd)),
                        hits=len(good),
                        late=(hit[pick] & early[pick]).sum(),
                        no_hit=(~hit[pick]).sum(),
                        reciprocal=both[good].sum(),
                        precision=y[pick].mean(),
                        score=p[pick].mean(),
                        shot_s=np.median(shot[e[good]]) / 64 if len(good) else np.nan,
                        damage_s=np.median(delay[good]) / 64 if len(good) else np.nan,
                    )
                )
        print(split, flush=True)
    df = pd.DataFrame(rows)
    assert (df.calls == df.hits + df.late + df.no_hit).all()
    df.to_csv(OUT / "gaptimely.csv", index=False)
    print(df.query("policy=='0.2' or (policy=='fixed' and split=='maps')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
