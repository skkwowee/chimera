"""First outside hit and conversion to a kill on the same directed edge. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldinjuryorder16 import OUT, compare, fit
from worldinjuryoutside16 import study
from worldinjuryparallel16 import main


def labels(r, z, external):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    first = np.zeros((len(r), 10, 10), bool)
    converted = np.zeros_like(first)
    lead = np.zeros(len(r), int)
    for k, rd in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [rd, rd + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - z["t"][k]
        valid = (a >= 0) & (b >= 0) & (a < 10) & (b < 10) & (a // 5 != b // 5) & (gun == 1) & (dt > 0) & (dt <= 64)
        valid &= external[k, a.clip(0, 9)] & external[k, b.clip(0, 9)]
        hit = valid & (kind == 0) & (hp > 0)
        if hit.any():
            lead[k] = dt[hit].min()
            chosen = hit & (dt == lead[k])
            first[k, a[chosen], b[chosen]] = True
            death = valid & (kind == 1) & (dt >= lead[k])
            converted[k, a[death], b[death]] = True
    return first, lead, converted & first


def conversion(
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
    features,
    p,
    swap,
    *,
    converted,
):
    target = converted[u, s, v].astype(float)
    sel = truth > 0
    weights = w[:, u[sel]] * truth[sel]
    x = np.c_[features, features[:, 3] * features[:, 8]]
    co = np.vstack(
        [fit(x[sel], target[sel], np.arange(sel.sum()), weights[b : b + 4], True, pen=30) for b in range(0, len(w), 4)]
    )
    rate = expit((x * co[fold[u]]).sum(1))
    co = coef(np.c_[matched, observed, total(side * truth), total(side * truth * target)], y)
    base = (matched * co[:, :-3]).sum(1)[:, None] + fn * co[:, -3, None]

    def price(sign, kill):
        return (expit(base + sign * (co[:, -2] + kill * co[:, -1])[:, None]) * focal).sum(1)

    null = price(0, 0)

    def shift(k):
        return np.where(side > 0, price(1, k)[u], price(-1, k)[u]) - null[u]

    delta = shift(0) * (1 - rate) + shift(1) * rate
    for name, mass in [("convert", p), ("rotated", p[swap])]:
        predictions[name] = null + total(delta * mass)
    predictions["blend"] = (predictions["kill"] + predictions["convert"]) / 2
    compare(
        rows,
        d,
        r,
        use,
        0,
        "conversion",
        split,
        {k: ((val - y) ** 2)[:, None] for k, val in predictions.items()},
        [("convert", k) for k in ["direct", "hit", "kill", "rotated"]] + [("hit", "kill"), ("blend", "kill")],
        ["winner"],
    )
    print(split, use.sum(), total(truth * target)[use].sum(), total(p * rate)[use].sum(), flush=True)


def run(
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
):
    args = (d, r, use, keep, split, w, fold, roster, external)
    context = (matched, coef, observed, focal, fn)
    kills = predictions.copy()
    study([], [], *args, first, lead, *context, kills, y)
    hit, time, converted = labels(r, roster["z"], external)
    study(rows, audit, *args, hit, time, *context, predictions, y)
    predictions.update(hit=predictions["full"], kill=kills["full"])
    study(rows, audit, *args, hit, time, *context, predictions, y, extension=partial(conversion, converted=converted))


if __name__ == "__main__":
    main(run, "worldinjuryhit16")
