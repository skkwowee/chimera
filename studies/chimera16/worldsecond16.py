"""Predict multiple shooters per target using first-hit alternatives. Development only."""

import numpy as np
import pandas as pd
from worldfocus16 import OUT, align, compare, design, development, expit, fit, inputs, labels
from worldreply16 import price


def times(ids, g, hit):
    s, v, tick, r = ids
    d = development()[0]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    stamp = np.full(hit.shape, 999)
    death = np.full((len(g), 10), 999)
    for j, h in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [h, h + 1])
        _, t, a, b, gun, kind, dmg = log[lo:hi].T
        lag = t - tick[j]
        ok = (lag > 0) & (lag <= 128) & (b >= 0)
        kill = ok & (kind == 1)
        np.minimum.at(death[j], b[kill], lag[kill])
        hurt = ok & (a >= 0) & (gun == 1) & (kind == 0) & (a // 5 != b // 5) & (dmg > 0)
        np.minimum.at(stamp[j], (a[hurt], b[hurt]), lag[hurt])
    np.testing.assert_array_equal(stamp < 999, hit)
    first = stamp.min(1)
    ties = hit & (stamp == first[:, None, :])
    weights = ties / ties.sum(1, keepdims=True).clip(min=1)
    lethal = (first < 999) & (first == death) & (ties.sum(1) == 1)
    assert not (lethal & (hit.sum(1) > 1)).any()
    print(
        "targets, unique lethal, tied, multiple",
        hit.any(1).sum(),
        lethal.sum(),
        (ties.sum(1) > 1).sum(),
        (hit.sum(1) > 1).sum(),
        flush=True,
    )
    return weights, lethal


def main():
    meta, g, folds, i, _, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    ids, bank = design(g, i, rev, paths, models)
    s, v = ids[:2]
    hit = labels(g, i, ids)
    first, lethal = times(ids, g, hit)
    multi = hit.sum(1) > 1
    n = len(g)
    edges = first[i, s, v]
    x = bank["cross"]
    keys, ix = np.unique(i * 10 + v, return_inverse=True)
    order = ix.argsort(kind="stable")
    assert len(keys) == 9 * n

    def pool(p):
        return np.bincount(i * 10 + v, p, minlength=n * 10).reshape(n, 10)

    def independent(w):
        a = np.zeros(hit.shape, float)
        a[i, s, v] = expit(x @ w)
        z = (1 - a).prod(1)
        return (1 - z - z * (a / (1 - a).clip(min=1e-12)).sum(1)).clip(0, 1)

    def weights(tr):
        for start in range(0, len(tr), 5):
            yield from fit(x, hit[i, s, v], np.arange(len(i)), tr[start : start + 5, i].astype(float), True, pen=35)

    def race(tr, test):
        result = np.zeros(len(i))
        for start in range(0, len(tr), 5):
            part = slice(start, start + 5)
            w = fit(x[order], edges[order], ix[order], tr[part][:, keys // 10].astype(float), True, pen=35)
            for a, b in zip(w, test[part], strict=True):
                rate = np.exp(x @ a)
                ids = b[i]
                result[ids] = rate[ids] / (1 + np.bincount(ix, rate)[ix[ids]])
        return result

    def conditional(z, target, tr, test, ok):
        selected = (edges > 0) & ok[i, v]
        j = i[selected]
        w = fit(z[selected], target[j, v[selected]], np.arange(len(j)), tr[:, j] * edges[selected], True, pen=35)
        return expit(np.einsum("ij,ij->i", w[test.argmax(0)[i]], z))

    def calibrate(tr, test, series):
        halves = np.unique(series, return_inverse=True)[1] % 2
        out = np.zeros_like(multi, float)
        for j, w in enumerate(weights(tr)):
            out[test[j]] = independent(w)[test[j]]
        inner = np.zeros((len(tr), n, 10))
        for h in [0, 1]:
            hold = halves == h
            for j, w in enumerate(weights(tr & ~hold)):
                inner[j, hold] = independent(w)[hold]
        calibrated = np.zeros_like(out)

        def features(a):
            return np.c_[np.ones(a.size), np.log(a.ravel().clip(1e-8) / np.maximum(1 - a.ravel(), 1e-8))]

        for k, t in enumerate(test):
            pick = tr[k, keys // 10]
            p = inner[k].ravel()[keys[pick]]
            u = multi.ravel()[keys[pick]]
            w = fit(features(p), u, np.arange(len(p)), np.ones((1, len(p))), True, pen=1)
            calibrated[t] = expit(features(out[t]) @ w[0]).reshape(-1, 10) * (out[t] > 0)
        return out, calibrated

    rows = []
    alerts = []
    # Aggregate each side's event as at least one target damaged by multiple shooters.
    side = multi.reshape(n, 2, 5).any(2)
    both = np.c_[side[:, 0] & ~side[:, 1], side[:, 1] & ~side[:, 0], side.all(1)]
    for split, (tr, test) in folds.items():
        use = test.any(0)
        p, q = calibrate(tr, test, meta.series.to_numpy()[g])
        pred = dict(independent=p, calibrated=q)
        mass = race(tr, test)
        alive = 1 - conditional(x, lethal, tr, test, np.ones_like(lethal))
        for key in ["cross", "pair", "misalign"]:
            z = bank[key]
            helper = bank["support"][:, bank["pair"].shape[1] :]
            following = conditional(np.c_[z, helper], multi, tr, test, ~lethal)
            pred[key] = pool(mass * alive * following)
        pred["single"] = pool(mass * conditional(np.c_[x, helper], multi, tr, test, np.ones_like(lethal)))
        pred["rate"] = pool(mass) * (tr @ multi.sum(1) / (tr @ hit.any(1).sum(1)))[test.argmax(0), None]
        direct, base, change = price(ctx, win, tr, test, both)
        winners = dict(direct=((direct - win) ** 2)[:, None])
        scores = {}
        for name, a in pred.items():
            assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
            scores[name] = ((a - multi) ** 2).sum(1, keepdims=True)
            r, l = (1 - (1 - a.reshape(n, 2, 5)).prod(2)).T
            winners[name] = ((base + (np.c_[r * (1 - l), l * (1 - r), r * l] * change).sum(1) - win) ** 2)[:, None]
            top = np.argsort(-a[use].ravel(), kind="stable")[:50]
            alerts.append(
                dict(
                    split=split,
                    model=name,
                    n=use.sum(),
                    expected=a[use].sum(),
                    actual=multi[use].sum(),
                    expected50=a[use].ravel()[top].sum(),
                    actual50=multi[use].ravel()[top].sum(),
                )
            )
        tests = [("cross", k) for k in pred if k != "cross"] + [("calibrated", "independent")]
        compare(rows, meta, g, use, 128, "damage", split, scores, tests, ["multiple"])
        # Control for the outcome regression itself by integrating training-fold prevalence.
        f = test.argmax(0)
        prior = (tr.astype(float) @ both / tr.sum(1, keepdims=True))[f]
        winners["prior"] = ((base + (prior * change).sum(1) - win) ** 2)[:, None]

        def outcomes(a):
            r, l = (1 - (1 - a.reshape(n, 2, 5)).prod(2)).T
            return np.c_[r * (1 - l), l * (1 - r), r * l]

        _, intercept, delta = price(ctx, win, tr, test, outcomes(hit.any(1).astype(float)))
        risk = outcomes(pool(mass))
        winners["first"] = ((intercept + (risk * delta).sum(1) - win) ** 2)[:, None]
        winners["first_prior"] = (
            (intercept + ((tr @ outcomes(hit.any(1).astype(float)) / tr.sum(1, keepdims=True))[f] * delta).sum(1) - win)
            ** 2
        )[:, None]
        # Preserve the predicted frequency of two-sided damage while switching the harmed side.
        winners["first_flip"] = ((intercept + (risk[:, [1, 0, 2]] * delta).sum(1) - win) ** 2)[:, None]
        extra = [
            ("cross", "direct"),
            ("cross", "prior"),
            ("calibrated", "direct"),
            ("calibrated", "prior"),
            ("first", "direct"),
            ("first", "first_prior"),
            ("first", "first_flip"),
            ("first", "cross"),
        ]
        compare(rows, meta, g, use, 128, "damage", split, winners, tests + extra, ["win"])
        print(split, flush=True)
    for key, items in [("scores", rows), ("alerts", alerts)]:
        pd.DataFrame(items).to_csv(OUT / f"worldsecond16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
