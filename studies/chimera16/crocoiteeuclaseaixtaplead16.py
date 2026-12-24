"""Predict defuse starts with at least half a second of warning."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapupdate16 import OUT, compare, data, folds, grid, models, sample, updates


def main():
    b, d, src, n, _ = data()
    entry = dict(sample(d))[200]
    ids, lag, o = updates(d, entry)
    r = entry["r"]
    delay = entry["delay"]
    y = delay <= 128
    assert np.array_equal(ids[lag == 0], np.arange(len(r)))
    assert (delay[ids] > lag).all()
    z = models(d, o)
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    rows = []
    rates = []
    for k, tr, te in folds(b, np.array([lookup[x] for x in code[r]])):
        assert not tr[te, np.arange(len(r))].any()
        history = {name: np.full(len(ids), np.nan) for name in ["any", "distance", "direct", "factor", "prior", "raw"]}
        for t in np.unique(lag):
            take = lag == t
            idx = ids[take]
            rr = r[idx]
            weights = tr[:, idx] / np.bincount(rr)[rr]
            timely = y[idx] & (delay[idx] >= t + 32)

            def predict(name, target, weights=weights, take=take, idx=idx, te=te):
                x = z[name][take]
                pen = np.full((len(weights), x.shape[1] + 1), 15.0)
                pen[:, :10] = 5
                return grid(x, target * 0.998 + 0.001, weights, pen)[te[idx], np.arange(len(idx))]

            event = predict("move", y[idx])
            fraction = predict("move", timely, weights * y[idx])
            pred = dict(
                any=event,
                distance=predict("distance", timely),
                direct=predict("move", timely),
                factor=event * fraction,
                prior=predict("prior", timely),
                raw=predict("raw", timely),
            )
            losses = {}
            for name, p in pred.items():
                history[name][take] = p
                losses[name] = np.c_[(p - timely) ** 2]
            pairs = [("direct", tag) for tag in ["any", "distance", "prior", "raw"]] + [
                ("factor", "any"),
                ("factor", "direct"),
            ]
            compare(rows, d, rr, rr >= 0, t, "eligible", k[:-1], losses, pairs, ["timely"])
        for name, pred in history.items():
            assert np.isfinite(pred).all()
            for cutoff in (0.35, 0.4, 0.45, 0.5, 0.6):
                hits = np.flatnonzero(pred >= cutoff)
                ix, first = np.unique(ids[hits], return_index=True)
                selected = hits[first]
                lead = delay[ix] - lag[selected]
                good = y[ix] & (lead >= 32)
                rates.append(
                    dict(
                        split=k[:-1],
                        model=name,
                        threshold=cutoff,
                        approaches=len(r),
                        starts=y.sum(),
                        possible=(y & (delay >= 32)).sum(),
                        alerts=len(ix),
                        timely=good.sum(),
                        late=(y[ix] & ~good).sum(),
                        false_alerts=(~y[ix]).sum(),
                        precision=good.mean() if len(ix) else np.nan,
                        median_ticks=np.median(lead[good]) if good.any() else np.nan,
                    )
                )
    for name, values in [("taplead", rows), ("tapleadrates", rates)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
