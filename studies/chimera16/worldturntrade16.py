"""Which opponent trades the opener in the second following the +64 read? Development only."""

from functools import partial

import numpy as np
from competition16 import degrees
from scipy.special import expit
from worldplantparity16 import assign, audit, compare, evaluate, main, race, study
from worldplantwindow16 import aux


def turns(
    rows,
    calls,
    d,
    r,
    q,
    use,
    split,
    train,
    fold,
    model,
    win,
    base,
    bomb,
    side,
    features,
    labels,
    plant,
    parity,
    traded,
    tied,
    t,
    ix,
    k,
    foe,
    trader,
    *,
    builder=None,
    response=None,
):
    # An already-dead opening victim can still receive kill credit.
    posthumous = (trader == t["v"][ix]) & traded & (parity <= 64)
    event = labels[:, 1] * (parity <= 64) * traded * ~posthumous
    f = np.where(foe)[1].reshape(-1, 4)
    y = event[:, None] * (f == trader[:, None])
    np.testing.assert_array_equal(y.sum(1), event)
    x = t["now"][ix]
    clear = t["wall"][ix] & ~t["smoke"][ix] & (x[:, :, 14, None] < 0.1)

    def pair(a):
        return np.stack([a[q[:, None], f, k[:, None]], a[q[:, None], k[:, None], f]], 2)

    def aim(angle):
        return pair(clear * np.exp(-angle / 16))

    current = aim(t["angle"][ix])

    def frozen(age):
        ids = np.flatnonzero(t["age"] == age)
        h = ids[np.searchsorted(t["g"][ids], t["g"][ix])]
        for key in ("g", "tick", "k", "r", "v"):
            np.testing.assert_array_equal(t[key][h], t[key][ix])
        old = x.copy()
        old[:, :, 3:5] = t["now"][h, :, 3:5]
        return aim(degrees(old))

    before = frozen(32)
    start = frozen(0)
    np.testing.assert_allclose(current, frozen(64), atol=1e-6)
    paths = features(0)[:, 2:]
    scene = np.c_[base, bomb, paths]
    u = np.repeat(q, 4)

    def flatten(z):
        return z.reshape(len(u), -1)

    pool = np.c_[
        scene[u],
        flatten(pair(clear)),
        flatten(np.exp(-np.linalg.norm(x[q[:, None], f, :3] - x[q, k, None, :3], axis=2) / 600)),
    ]

    if response is not None:
        return response(
            rows,
            calls,
            d,
            r,
            q,
            use,
            split,
            train,
            fold,
            model,
            win,
            t,
            ix,
            k,
            f,
            current,
            pool,
            base,
            bomb,
            side,
            paths,
        )

    def forecast(z):
        design = np.c_[pool, flatten(z)]
        co = model(design, y.ravel(), u)
        rate = np.exp((design * co[fold[u]]).sum(1)).reshape(-1, 4)
        return rate / (1 + rate.sum(1, keepdims=True))

    def history(old):
        return np.concatenate([current, old, np.maximum(current - old, 0)], 2)

    bank = dict(
        now=current,
        half=before,
        opening=start,
        old_foe=np.stack([before[:, :, 0], current[:, :, 1]], 2),
        old_opener=np.stack([current[:, :, 0], before[:, :, 1]], 2),
        peer=np.roll(current, 1, axis=1),
        history=history(before),
        swap=history(np.roll(before, 1, axis=1)),
    )
    scores = {}
    context = np.c_[base, bomb * side[:, None], paths, current.max(1)]
    tests = [("now", key) for key in bank if key != "now"] + [("history", "swap")]
    value_tests = [("now", "direct"), ("now", "half"), ("aux", "neural"), ("aux", "sham"), ("aux", "direct")]
    if builder is not None:
        bank, tests, value_tests, extra = builder(t, ix, q, k, f, current)
        context = np.c_[context, extra]
    target = 0.998 * win + 0.001
    co = model(np.c_[context, event], target, q)[fold]
    raw = (context * co[:, :-1]).sum(1)

    def loss(p):
        return ((p - win) ** 2)[:, None]

    winners = dict(direct=loss(expit((context * model(context, target, q)[fold]).sum(1))))
    for name, z in bank.items():
        p = forecast(z)
        prob = p.sum(1)
        diff = (prob - event) ** 2
        conditional = ((p / prob[:, None] - y) ** 2).sum(1) * event
        scores[name] = np.c_[diff, ((p - y) ** 2).sum(1) + diff, conditional]
        winners[name] = loss(expit(raw) + (expit(raw + co[:, -1]) - expit(raw)) * prob)
        best = p.argmax(1)
        for cutoff in [0.1, 0.25, 0.5]:
            take = use & ~tied & (p.max(1) >= cutoff)
            ok = take & (y[q, best] == 1)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    events=event[use].sum(),
                    expected=prob[use].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    top=((y[q, best] == 1) & use).sum(),
                    false=(take & ~ok).sum(),
                    wrong=(take & ~ok & (event == 1)).sum(),
                    forecast=p.max(1)[take].sum(),
                    half=(ok & (parity >= 32)).sum(),
                )
            )
    compare(rows, d, r, use, 64, "trade", split, scores, tests, ["event", "identity", "conditional_mass"])
    for name, p in zip(["neural", "aux", "sham"], aux(context, win, event, train, fold, use)[:, :, 0].T, strict=True):
        winners[name] = loss(p)
    compare(
        rows,
        d,
        r,
        use,
        64,
        "value",
        split,
        winners,
        value_tests,
        ["winner"],
    )
    print(split, event[use].sum(), flush=True)


def run(handler, prefix):
    main(
        partial(
            study,
            analysis=partial(
                evaluate,
                extension=partial(
                    assign, extension=partial(audit, extension=partial(race, extension=handler, identity=True))
                ),
            ),
            prefix=prefix,
        )
    )


if __name__ == "__main__":
    run(turns, "worldturntrade16")
