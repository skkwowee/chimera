"""First eligible preplant kill per round. Nested spectator forecasts on development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldchaincarrier16 import OUT, evaluate, fit, main, study, train, winner
from worldconverge16 import before


def run(d, x, event, win, series, ids, sample, w, now, k, base, plant, c4, line, route):
    keys = ["series", "demo", "round"]
    ix = d.groupby(keys).kill_tick.idxmin().to_numpy()
    frame = d.iloc[ix].reset_index(drop=True)
    assert not frame.duplicated(keys).any() and frame.kill_row.is_unique
    n = len(ix)
    raw = np.c_[x[ix], base[ix]]
    a = np.c_[np.ones(n), raw]
    win, series, ids, plant = win[ix], series[ix], ids[ix], plant[ix]
    early = before(frame, plant)
    label = plant.astype(int) + early
    assert np.all(~early | plant)
    assert np.array_equal(np.unique(ids), np.arange(sample.shape[1]))
    print(n, np.bincount(label), flush=True)
    rows = []

    def forecast(mask, fold):
        # Two marginal ridge forecasts. Project any crossing onto the ordered cone.
        p = np.column_stack([fit(a[mask], y[mask], fold, series[mask]) for y in (plant, early)])
        cross = p[:, 1] > p[:, 0]
        p[cross] = p[cross].mean(1, keepdims=True)
        return p

    for split, fold in [("series", ids % 5), ("maps", np.unique(frame["map"], return_inverse=True)[1])]:
        outer = forecast(np.ones(n, bool), fold)
        scores = np.full((n, 6), np.nan)
        placebo = np.full(n, np.nan)
        stacked = np.full(n, np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            assert not np.intersect1d(series[tr], series[te]).size
            if split == "maps":
                assert not np.intersect1d(frame["map"][tr], frame["map"][te]).size
            p = np.zeros_like(outer)
            p[te] = outer[te]
            p[tr] = forecast(tr, ids[tr] % 3)
            one = train(raw, np.c_[p[:, 0], np.zeros(n)], win, label, tr, te)
            both = train(raw, p, win, label, tr, te)
            np.testing.assert_allclose(one[:, :2], both[:, :2], atol=1e-6)
            scores[te] = np.c_[one, both[:, 2:]]
            wrong = label.copy()
            wrong[tr] = np.random.default_rng(16 + int(f)).permutation(label[tr])
            alt = train(raw, p, win, wrong, tr, te)
            np.testing.assert_allclose(alt[:, 0], both[:, 0], atol=1e-6)
            placebo[te] = alt[:, 1]
            stacked[te] = fit(np.c_[a, p], win, fold, series, masks=[(tr, te)])[te]
        assert np.isfinite(scores).all()
        pred = dict(zip(["direct", "aux", "plant", "plant_aux", "both", "both_aux"], scores.T, strict=True))
        pred["ridge"] = fit(a, win, fold, series)
        pred.update(
            shuffle=placebo,
            ridge_stack=stacked,
            state=fit(a[:, :13], win, fold, series),
            state_site=fit(np.c_[a[:, :13], base[ix]], win, fold, series),
        )
        assert all(np.isfinite(v).all() for v in pred.values())

        def record(task, y, name, p, ref, q, split=split):
            loss = (p - y) ** 2
            diff = loss - (q - y) ** 2
            sums = np.bincount(ids, weights=diff)
            count = np.bincount(ids)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            alert = p >= 0.5
            hit = alert & (y == 1)
            lead = (
                (frame.plant_tick - frame.kill_tick).to_numpy() / 64
                if task != "winner"
                else (frame.round_end - frame.kill_tick).to_numpy() / 64
            )
            rows.append(
                dict(
                    split=split,
                    task=task,
                    n=n,
                    model=name,
                    ref=ref,
                    brier=loss.mean(),
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    expected=p.mean(),
                    observed=y.mean(),
                    alerts=alert.sum(),
                    false_alarms=(alert & ~hit).sum(),
                    hits=hit.sum(),
                    positives=int(y.sum()),
                    median_seconds_hit=np.median(lead[hit]) if hit.any() else -1,
                )
            )

        for name, ref in [
            ("direct", "direct"),
            ("aux", "shuffle"),
            ("shuffle", "direct"),
            ("ridge_stack", "ridge"),
            ("state", "ridge"),
            ("state_site", "state"),
            ("state_site", "ridge"),
            ("aux", "direct"),
            ("plant", "direct"),
            ("both", "direct"),
            ("both", "plant"),
            ("both_aux", "aux"),
            ("both_aux", "direct"),
            ("both_aux", "both"),
            ("plant_aux", "aux"),
            ("ridge", "direct"),
            ("both_aux", "ridge"),
        ]:
            record("winner", win, name, pred[name], ref, pred[ref])
        for j, (task, target) in enumerate([("plant", plant), ("before", early)]):
            prior = np.array([target[~np.isin(series, series[fold == f])].mean() for f in np.unique(fold)])
            record(task, target, "forecast", outer[:, j], "train_rate", prior[np.searchsorted(np.unique(fold), fold)])
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldfirstplantwin16_scores.csv", index=False, float_format="%.10f")


def bridge(d, k, now, *args):
    return winner(d, k, now, *args, extension=partial(evaluate, now=now, k=k, extension=run))


if __name__ == "__main__":
    main(extension=partial(study, winner=bridge))
