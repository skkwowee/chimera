"""Nested development calibration for next damage source and no-event forecasts."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from worldhold16 import OUT, joint, main, run


def platt(raw, y, test):
    x = np.c_[np.ones(len(raw)), logit(raw)]
    w = np.array([0.0, 1.0])
    for _ in range(30):
        p = expit(x @ w)
        step = np.linalg.solve(x.T @ ((p * (1 - p))[:, None] * x), x.T @ (p - y))
        w -= step
        if abs(step).max() < 1e-8:
            break
    assert abs(step).max() < 1e-7
    return expit(w[0] + w[1] * logit(test))


def conditional(p, beta):
    v = p[:, :10] ** beta
    return v / v.sum(1, keepdims=True)


def nested(x, r, i, y, series, fold, *, audit=None):
    raw = joint(x, r, i, y, series, fold)
    out = {key: np.full_like(raw, np.nan) for key in ("event", "identity", "both")}
    named = np.full(len(y), np.nan)
    for f in np.unique(fold):
        test = fold == f
        train = ~np.isin(series, series[test])
        keep = train[r]
        sub = np.cumsum(train) - 1
        local = sub[r[keep]]
        assert np.array_equal(np.flatnonzero(train)[local], r[keep])
        labels = y[train]
        inner = np.unique(series[train], return_inverse=True)[1] % 4
        p = joint(x[keep], local, i[keep], labels, series[train], inner)
        held = raw[test]
        if audit is not None:
            audit(train, test, p, held, labels)
        pos = labels < 10
        event = platt(1 - p[:, 10], pos, 1 - held[:, 10])
        named[test] = platt(p[:, :10].max(1), p[:, :10].argmax(1) == labels, held[:, :10].max(1))

        def objective(beta, actors=labels[pos], mat=p[pos]):
            return -np.log(conditional(mat, beta)[np.arange(len(actors)), actors]).mean()

        fit = minimize_scalar(objective, bounds=(0.1, 4), method="bounded")
        assert fit.success
        for name in out:
            mass = 1 - held[:, 10] if name == "identity" else event
            cond = conditional(held, 1 if name == "event" else fit.x)
            out[name][test] = np.c_[cond * mass[:, None], 1 - mass]
    for v in out.values():
        np.testing.assert_allclose(v.sum(1), 1)
        np.testing.assert_array_equal(v[:, :10].argmax(1), raw[:, :10].argmax(1))
        assert np.all(v[raw == 0] == 0)
    assert np.isfinite(named).all()
    return dict(raw=raw, **out), named


def score(frame, r, i, y, lead, bank):
    series = frame.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))

    def interval(diff):
        sums = np.bincount(ids, weights=diff)
        return np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])

    rows = []
    calls = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(frame["map"], return_inverse=True)[1])]:
        preds, named = nested(bank["history"], r, i, y, series, fold)
        correct = preds["raw"][:, :10].argmax(1) == y
        for name, p in preds.items():
            loss = -np.log(p[np.arange(len(y)), y])
            if name == "raw":
                baseline = loss
            diff = loss - baseline
            low, high = interval(diff)
            rows.append(
                dict(
                    split=split,
                    model=name,
                    nll=loss.mean(),
                    delta=diff.mean(),
                    low=low,
                    high=high,
                    brier=((1 - p[:, 10] - (y < 10)) ** 2).mean(),
                )
            )
        for name, q in {**{k: v[:, :10].max(1) for k, v in preds.items()}, "named": named}.items():
            loss = (q - correct) ** 2
            if name == "raw":
                ref = loss
            low, high = interval(loss - ref)
            for threshold in (0.25, 0.5, 0.7):
                call = q >= threshold
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        n=len(y),
                        threshold=threshold,
                        calls=call.sum(),
                        expected=q[call].sum(),
                        false=(call & ~correct).sum(),
                        quarter=(call & correct & (lead >= 16)).sum(),
                        brier=loss.mean(),
                        delta=(loss - ref).mean(),
                        low=low,
                        high=high,
                    )
                )
    for suffix, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worldactorcal16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(run, audit=score), with_state=True, with_history=True)
