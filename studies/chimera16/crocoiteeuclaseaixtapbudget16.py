"""Fixed-volume retrospective review and nested training-only thresholds."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapbrake16 import OUT, folds, grid, prepare


def forecasts(x, train, fold, inner, r, ids, lag, delay):
    mask = np.stack([train] + [train & (inner != s) for s in range(4)], 1)
    assert not mask[:, 1 + inner, np.arange(len(r))].any()
    assert not train[fold, np.arange(len(r))].any()
    scores = np.full(len(ids), np.nan)
    peaks = np.full(train.shape, -np.inf)
    for t in np.unique(lag):
        take = lag == t
        ix = ids[take]
        rr = r[ix]
        y = (delay[ix] <= 128) & (delay[ix] >= t + 32)
        weights = mask[:, :, ix].reshape(-1, len(ix)) / np.bincount(rr)[rr]
        pen = np.full((len(weights), x.shape[1] + 1), 15.0)
        pen[:, :10] = 5
        p = grid(x[take], y * 0.998 + 0.001, weights, pen).reshape(len(train), 5, len(ix))
        scores[take] = p[fold[ix], 0, np.arange(len(ix))]
        peaks[:, ix] = np.maximum(peaks[:, ix], p[:, 1 + inner[ix], np.arange(len(ix))])
    assert np.isfinite(peaks).all() and np.isfinite(scores).all()
    return scores, peaks


def main():
    b, d, r, ids, lag, delay, y, z, source = prepare()
    series = np.unique(d.iloc[r].series, return_inverse=True)[1]
    size = series.max() + 1
    inner = np.random.default_rng(981).permutation(size)[series] % 4
    w = np.random.default_rng(299).multinomial(size, np.full(size, 1 / size), size=2500)[:, series]
    rows = []
    for k, tr, te in folds(b, source):
        train = tr[np.unique(te)]
        fold = np.searchsorted(np.unique(te), te)
        reference = {}
        for name in ("move", "path", "turn", "old", "swap", "raw"):
            scores, peaks = forecasts(z[name], train, fold, inner, r, ids, lag, delay)
            maximum = np.zeros(len(r))
            np.maximum.at(maximum, ids, scores)
            for fraction in (0.15, 0.25, 0.35, 0.45):
                thresholds = np.array(
                    [np.sort(p[m])[-round(m.sum() * fraction)] for p, m in zip(peaks, train, strict=True)]
                )
                exact = np.sort(maximum)[-round(len(r) * fraction)]
                for mode, cut in [("nested", thresholds[fold]), ("review", np.full(len(r), exact))]:
                    selected = np.flatnonzero(scores >= cut[ids])
                    ix, first = np.unique(ids[selected], return_index=True)
                    if mode == "review":
                        assert len(ix) == round(len(r) * fraction)
                    lead = delay[ix] - lag[selected[first]]
                    timely = y[ix] & (lead >= 32)
                    alerts = np.zeros(len(r))
                    hits = np.zeros(len(r))
                    alerts[ix] = 1
                    hits[ix] = timely
                    key = (mode, fraction)
                    if name == "move":
                        reference[key] = (hits, alerts)
                    h0, a0 = reference[key]

                    def ratio(num, den, w=w):
                        return (w @ num) / (w @ den).clip(1)

                    dp = ratio(hits, alerts) - ratio(h0, a0)
                    dr = ratio(hits - h0, y)
                    pl, ph = np.quantile(dp, [0.025, 0.975])
                    rl, rh = np.quantile(dr, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=k[:-1],
                            mode=mode,
                            budget=fraction,
                            model=name,
                            alerts=len(ix),
                            timely=timely.sum(),
                            late=(y[ix] & ~timely).sum(),
                            false_alerts=(~y[ix]).sum(),
                            median_ticks=np.median(lead[timely]) if timely.any() else np.nan,
                            precision=timely.mean(),
                            recall=timely.sum() / y.sum(),
                            precision_delta=timely.mean() - h0.sum() / a0.sum(),
                            precision_low=pl,
                            precision_high=ph,
                            recall_delta=(hits - h0).sum() / y.sum(),
                            recall_low=rl,
                            recall_high=rh,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapbudget.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
