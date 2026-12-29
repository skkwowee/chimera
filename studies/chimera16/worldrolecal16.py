"""Matched-coverage offline ranking of next damage calls. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from worldactorcal16 import OUT, main, nested, run


def ridge(x, y, held):
    w = np.zeros(x.shape[1])
    reg = np.diag([0.0, 0.0] + [4.0] * (len(w) - 2))
    for _ in range(40):
        p = expit(x @ w)
        step = np.linalg.solve(x.T @ ((p * (1 - p))[:, None] * x) + reg, x.T @ (p - y) + reg @ w)
        w -= step
        if abs(step).max() < 1e-8:
            break
    assert abs(step).max() < 1e-7
    return expit(held @ w)


def fit_scores(result, features, lead, train, test, p, held, labels):
    def design(matrix, mask):
        who = matrix[:, :10].argmax(1)
        ix = np.arange(len(who))
        z = features[mask][ix, who]
        assert (z[:, 0] == 1).all()
        base = np.c_[z[:, 0], logit(matrix[ix, who])]
        role = z[:, 1:4]
        fire = z[:, 6:12]
        sight = z[:, 12:15]
        full = np.c_[base, role, fire, sight, fire[:, 1, None] * sight]
        return who, dict(
            role=np.c_[base, role], fire=np.c_[base, fire], both=np.c_[base, role, fire], exposure=full, early=full
        )

    actor, bank = design(p, train)
    _, other = design(held, test)
    for name, x in bank.items():
        target = actor == labels
        if name == "early":
            target &= lead[train] >= 16
        result.setdefault(name, np.full(len(lead), np.nan))[test] = ridge(x, target, other[name])


def select(q, fold, rate):
    use = np.zeros(len(q), bool)
    for f in np.unique(fold):
        ix = np.flatnonzero(fold == f)
        order = ix[np.argsort(-q[ix], kind="stable")]
        use[order[: round(rate * len(ix))]] = True
    return use


def score(frame, r, i, y, lead, bank):
    series = frame.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    features = np.zeros((len(y), 10, 15))
    features[r, i] = bank["base"]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))

    def interval(v):
        sums = np.bincount(ids, weights=v)
        return np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])

    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(frame["map"], return_inverse=True)[1])]:
        scores = {}
        preds, named = nested(bank["history"], r, i, y, series, fold, audit=partial(fit_scores, scores, features, lead))
        correct = preds["raw"][:, :10].argmax(1) == y
        timely = correct & (lead >= 16)
        for rate in (0.02, 0.05, 0.10):
            ref = select(named, fold, rate)
            for name, q in dict(named=named, **scores).items():
                assert np.isfinite(q).all()
                call = select(q, fold, rate)
                assert call.sum() == ref.sum()
                target = timely if name == "early" else correct
                err = (q - target) ** 2
                change = call.astype(float) - ref
                lo, hi = interval(change * correct / call.mean())
                elo, ehi = interval(change * timely / call.mean())
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        rate=rate,
                        calls=call.sum(),
                        overlap=(call & ref).sum(),
                        expected=q[call].sum(),
                        false=(call & ~correct).sum(),
                        quarter=(call & timely).sum(),
                        brier=err.mean(),
                        low=lo,
                        high=hi,
                        early_low=elo,
                        early_high=ehi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldrolecal16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(run, audit=score), with_state=True, with_history=True)
