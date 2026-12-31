"""Forecast first teammate intervention with at least 250 ms warning, development only."""

import numpy as np
import pandas as pd
from worldrelayhit16 import OUT, fit, observations


def main():
    d, keys, stamp, broken, open_now, lead, _, quiet, opts = observations()
    scores, calls = [], []
    for scope, mask in [("break", broken), ("open", open_now)]:
        sub = d.loc[mask].reset_index(drop=True)
        groups = np.unique(keys[mask], return_inverse=True)[1]
        wt = 1 / np.bincount(groups)[groups]
        series = np.unique(sub.series, return_inverse=True)[1]
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        den = np.bincount(series, weights=wt)[sample].sum(1)
        names = sub.pair.str.split("|", regex=False)
        delay = lead[mask]
        anyhit = delay <= 64
        timely = anyhit & (delay >= 16)
        fresh = timely & quiet[mask]
        print(scope, len(delay), anyhit.sum(), timely.sum(), fresh.sum(), flush=True)
        order = np.argsort(stamp[mask], kind="stable")
        for split, fold in [
            ("series", series % 5),
            ("maps", np.unique(sub["map"], return_inverse=True)[1]),
            ("teams", np.unique(sub.pair, return_inverse=True)[1]),
        ]:
            masks = []
            for val in np.unique(fold):
                te = fold == val
                tr = ~np.isin(series, series[te])
                if split == "teams":
                    tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
                masks.append((tr, te))

            def predict(x, y, mask=mask, series=series, masks=masks, wt=wt):
                return fit(x[mask], y.astype(float), None, series, masks=masks, sample_weight=wt)

            original = predict(opts["cover"], anyhit)
            for task, y in [("timely", timely), ("quiet", fresh)]:
                pred = {k: predict(x, y) for k, x in opts.items()}
                pred["rate"] = predict(opts["base"][:, :1], y)
                pred["original"] = original
                meta = dict(scope=scope, split=split, task=task, n=len(y), positive=y.sum())
                loss = (pred["cover"] - y) ** 2
                for name, prob in pred.items():
                    if name != "cover":
                        ref = (prob - y) ** 2
                        delta = np.bincount(series, weights=wt * (loss - ref))
                        low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                        scores.append(
                            dict(
                                **meta,
                                ref=name,
                                brier=np.average(loss, weights=wt),
                                reference=np.average(ref, weights=wt),
                                delta=np.average(loss - ref, weights=wt),
                                low=low,
                                high=high,
                            )
                        )
                    for cutoff in (0.1, 0.2):
                        sel = order[prob[order] >= cutoff]
                        sel = sel[np.unique(groups[sel], return_index=True)[1]]
                        hits = sel[y[sel]]
                        assert (delay[hits] >= 16).all()
                        calls.append(
                            dict(
                                **meta,
                                model=name,
                                cutoff=cutoff,
                                alerts=len(sel),
                                correct=len(hits),
                                errors=len(sel) - len(hits),
                                early=(delay[sel] < 16).sum(),
                                expected=prob[sel].sum(),
                                positive_rounds=len(np.unique(groups[y])),
                                median_seconds=np.median(delay[hits]) / 64 if len(hits) else np.nan,
                            )
                        )
    for k, rows in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(rows).to_csv(OUT / f"worldrelayearly16_{k}.csv", index=False)


if __name__ == "__main__":
    main()
