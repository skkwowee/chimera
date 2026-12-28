"""Compete all directed gun kill pairs at +16. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengeadvance16 import OUT, compare, fit, rotate, run, study
from worldavengebasis16 import state_design
from worldbroad16 import core, development


def labels(tick, u, s, v, *, first=None):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    lookup = np.full((len(ids), 10, 10), -1)
    lookup[u, s, v] = np.arange(len(u))
    target = np.zeros(len(u), bool)
    lead = np.zeros(len(ids))
    for i in np.unique(u):
        lo, hi = np.searchsorted(log[:, 0], [ids[i], ids[i] + 1])
        _, stamp, a, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - tick[i]
        legal = (dt > 0) & (dt <= 128) & (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1) & (kind == 1)
        if not legal.any():
            continue
        j = np.flatnonzero(legal & (dt == dt[legal].min()))
        if first is not None:
            first[i] = dt[j[0]]
        if len(j) == 1:
            e = lookup[i, a[j[0]], b[j[0]]]
            assert e >= 0 and dt[j[0]] > 16
            target[e] = True
            lead[i] = (dt[j[0]] - 16) / 64
    return target, lead, lookup[u, v, s]


def race(
    rows,
    split,
    meta,
    g,
    use,
    k,
    sw,
    truth,
    down,
    ctx,
    side,
    pool,
    full,
    risk,
    value,
    y,
    values,
    f,
    *,
    w,
    fold,
    actor,
    current,
    tick,
    cache,
    audit,
    extension=None,
):
    now, u, s, v, who, _, _, old, new = cache["inputs"]
    target, lead, rev = labels(tick, u, s, v)
    idx, group = np.unique(u, return_inverse=True)
    repeat = s == actor[u]
    trade = v == actor[u]
    elsewhere = ~(trade | repeat)
    np.testing.assert_array_equal(target[trade], truth)
    sign = np.where(s < 5, 1.0, -1.0)

    def total(a):
        return np.bincount(u, a, minlength=len(g))

    def features(x, data):
        gap = x[u, v, :3] - x[u, s, :3]
        gap[:, 2] -= 19
        dist = np.linalg.norm(gap, axis=1).clip(1)
        yaw, pitch = np.deg2rad(x[u, s, 3:5]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        aim = np.exp(-np.rad2deg(np.arccos(((gap * view).sum(1) / dist).clip(-1, 1))) / 15)
        return np.c_[
            np.ones(len(u)),
            sign,
            repeat,
            trade,
            x[u, s, 5] / 100,
            x[u, v, 5] / 100,
            np.exp(-dist / 650),
            aim,
            aim[rev],
            data["flash"],
            data["hit"],
        ]

    def predict(mat):
        co = np.vstack([fit(mat, target, group, w[j : j + 5, idx], True, pen=30) for j in range(0, len(w), 5)])
        rate = np.exp((mat * co[fold[u]]).sum(1))
        return rate / (1 + total(rate)[u])

    state = state_design(ctx, side, use)[0]
    pen = torch.full((state.shape[1],), 30.0, device="cuda", dtype=torch.float64)
    pen[-4:] = 10

    def loss(p):
        assert ((p >= 0) & (p <= 1)).all()
        return ((p - y) ** 2)[:, None]

    winners = {"direct": loss(expit((state * value(state, pen=pen)).sum(1)))}

    def price(flags):
        obs = np.column_stack([total(target * col) for col in flags.T])
        co = value(np.c_[state, obs], pen=torch.cat([pen, pen.new_full((flags.shape[1],), 30)]))
        raw = (state * co[:, : state.shape[1]]).sum(1)
        null = expit(raw)
        shift = expit(raw[u] + (co[u, state.shape[1] :] * flags).sum(1)) - null[u]
        return lambda prob: loss(null + total(prob * shift))

    simple = price(sign[:, None])
    role = price(sign[:, None] * np.c_[repeat, trade, elsewhere])
    mat = features(now, new)
    fresh = predict(mat)
    swap = rotate(10 * u + v)
    scores = {}
    for name, p in [
        ("fresh", fresh),
        ("initial", predict(features(current, old))),
        ("basic", predict(mat[:, :7])),
        ("swap", fresh[swap]),
    ]:
        err = p - target
        null = total(err) ** 2
        scores[name] = np.c_[
            total(err**2) + null,
            sum(total(err * m) ** 2 for m in [repeat, trade, elsewhere]) + null,
            total(err * trade) ** 2,
        ]
        winners[name] = simple(p)
        winners[name + "Role"] = role(p)
        peak = np.zeros(len(g))
        np.maximum.at(peak, u, p)
        chosen = np.full(len(g), len(p))
        np.minimum.at(chosen, u[p == peak[u]], np.flatnonzero(p == peak[u]))
        for cutoff in [0.2, 0.4, 0.6]:
            call = use & (peak >= cutoff)
            ok = call & np.r_[target, False][chosen]
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    repeat=total(target * repeat)[use].sum(),
                    trade=total(target * trade)[use].sum(),
                    elsewhere=total(target * elsewhere)[use].sum(),
                    calls=call.sum(),
                    correct=ok.sum(),
                    false=(call & ~ok).sum(),
                    expected=peak[call].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    second=(ok & (lead >= 1)).sum(),
                )
            )
    scores["tradeOnly"] = ((pool(full) - pool(truth)) ** 2)[:, None]
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "competition",
        split,
        scores,
        [("fresh", j) for j in ("initial", "basic", "swap")],
        ["pair", "role", "trade"],
    )
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "binary",
        split,
        {j: scores[j][:, -1:] for j in ("fresh", "tradeOnly")},
        [("fresh", "tradeOnly")],
        ["trade"],
    )
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "race_value",
        split,
        winners,
        [
            ("fresh", "direct"),
            ("freshRole", "direct"),
            ("freshRole", "fresh"),
            ("fresh", "initial"),
            ("freshRole", "swapRole"),
        ],
        ["winner"],
    )
    if extension is not None:
        extension(
            rows, split, meta, g, use, u, s, v, sign, now, target, fresh, mat, total, state, pen, value, loss, winners
        )
    print(audit[-1], flush=True)


def experiment(
    split,
    meta,
    g,
    mask,
    w,
    fold,
    clocks,
    h,
    row,
    p,
    q,
    actor,
    dead,
    after,
    current,
    role,
    designs,
    second,
    lookup,
    tick,
    *args,
    cache,
    rows,
    audit,
    extension=None,
):
    callback = partial(
        race, extension=extension, w=w, fold=fold, actor=actor, current=current, tick=tick, cache=cache, audit=audit
    )
    study(
        split,
        meta,
        g,
        mask,
        w,
        fold,
        clocks,
        h,
        row,
        p,
        q,
        actor,
        dead,
        after,
        current,
        role,
        designs,
        second,
        lookup,
        tick,
        *args,
        cache=cache,
        rows=rows,
        calls=[],
        extension=callback,
    )


if __name__ == "__main__":
    rows = []
    audit = []
    run(partial(experiment, cache={}, rows=rows, audit=audit), motion=True)
    for name, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengerace16_{name}.csv", index=False, float_format="%.10f")
