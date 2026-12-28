"""Competing first gun kills outside both injury participants. Development only."""

import numpy as np
from scipy.special import expit
from worldinjuryparallel16 import compare, fit, main, rotate


def study(
    rows,
    audit,
    d,
    r,
    use,
    keep,
    split,
    w,
    fold,
    roster,
    external,
    first,
    lead,
    matched,
    coef,
    observed,
    focal,
    fn,
    predictions,
    y,
    *,
    extension=None,
):
    team = np.arange(10) // 5
    u, s, v = np.where(keep[:, None, None] & external[:, :, None] & external[:, None, :] & (team[:, None] != team))
    idx, h = np.unique(u, return_inverse=True)

    def total(x):
        return np.bincount(u, x, minlength=len(r))

    num = first.sum((1, 2))
    truth = first[u, s, v] / num[u].clip(1)
    np.testing.assert_allclose(total(truth)[keep], lead[keep] > 0)
    side = np.where(s < 5, 1, -1)
    x = roster["x"]
    lookup = np.full(first.shape, -1)
    lookup[u, s, v] = np.arange(len(u))
    rev = lookup[u, v, s]
    np.testing.assert_array_equal(rev[rev], np.arange(len(u)))
    near = np.exp(-np.linalg.norm(x[u, s, :3] - x[u, v, :3], axis=1) / 650)
    info = np.c_[x[u, s, 5] / 100, x[u, s, 7] / 4500, x[u, s, 8].clip(0, 30) / 30, x[u, s, 9:11]]
    base = np.c_[np.ones(len(u)), side, near, info, info[rev]]

    def view(l, a):
        return np.c_[l[u, s, v], a[u, s, v]]

    current = view(roster["line"], roster["aim"])
    old = view(roster["old"], roster["earlier"])

    def pair(f):
        return np.c_[base, f, f[rev]]

    def fit_pair(features):
        co = np.vstack([fit(features, truth, h, w[b : b + 4, idx], True, pen=30) for b in range(0, len(w), 4)])
        rate = np.exp((features * co[fold[u]]).sum(1))
        return rate / (1 + total(rate)[u])

    full = fit_pair(pair(current))
    key = 10 * u + v
    uniform = np.bincount(key, full)[key] / np.bincount(key)[key]
    swap = rotate(key)
    if extension is not None:
        return extension(
            rows,
            audit,
            d,
            r,
            use,
            keep,
            split,
            w,
            fold,
            roster,
            external,
            first,
            lead,
            matched,
            coef,
            observed,
            focal,
            fn,
            predictions,
            y,
            u,
            s,
            v,
            rev,
            side,
            truth,
            total,
            pair(current),
            full,
            swap,
        )
    sym = fit_pair(np.c_[base, current + current[rev]])
    bank = dict(
        full=full, local=fit_pair(base), old=fit_pair(pair(old)), symmetric=sym, uniform=uniform, wrong=full[swap]
    )
    tests = [("full", name) for name in bank if name != "full"]
    # Value of the first outside kill only, conditional on the two focal deaths.
    co = coef(np.c_[matched, observed, total(side * truth)], y)
    val = (matched * co[:, :-2]).sum(1)[:, None] + fn * co[:, -2, None]

    def price(a):
        return (expit(val + a * co[:, -1, None]) * focal).sum(1)

    null = price(0)
    shift = np.where(side > 0, price(1)[u], price(-1)[u]) - null[u]
    scores = {}
    for name, p in bank.items():
        assert (total(p) < 1).all()
        err = p - truth
        victim = np.bincount(key, err, minlength=10 * len(r)).reshape(-1, 10)
        scores[name] = np.c_[
            total(err**2) + total(err) ** 2,
            (victim**2).sum(1) + total(err) ** 2,
            total(err) ** 2,
            total(err * side) ** 2,
        ]
        predictions[name] = null + total(shift * p)
        peak = np.zeros(len(r))
        np.maximum.at(peak, u, p)
        select = p == peak[u]
        pick = np.full(len(r), len(u))
        np.minimum.at(pick, u[select], np.flatnonzero(select))
        for cutoff in [0.1, 0.25, 0.5]:
            take = use & (num <= 1) & (peak >= cutoff)
            ok = take & (np.r_[truth, 0][pick] == 1)
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    eligible=(use & (total(np.ones(len(u))) > 0)).sum(),
                    events=(use & (num > 0)).sum(),
                    ties=(use & (num > 1)).sum(),
                    expected=total(p)[use].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    forecast=peak[take].sum(),
                    half=(ok & (lead >= 32)).sum(),
                )
            )
    for control in ["uniform", "wrong"]:
        np.testing.assert_allclose(scores["full"][:, 1:], scores[control][:, 1:], atol=1e-9)
        np.testing.assert_allclose(predictions["full"], predictions[control], atol=1e-9)
    compare(rows, d, r, use, 0, "outside", split, scores, tests, ["pair", "victim", "event", "net"])
    compare(
        rows,
        d,
        r,
        use,
        0,
        "price",
        split,
        {k: ((p - y) ** 2)[:, None] for k, p in predictions.items()},
        tests + [("full", "pair"), ("full", "direct"), ("pair", "direct")],
        ["winner"],
    )
    print(split, rows[-1], flush=True)


if __name__ == "__main__":
    main(study, "worldinjuryoutside16")
