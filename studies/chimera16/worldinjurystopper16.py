"""Attacker death before or after the next outgoing hit. Development only."""

import numpy as np
from scipy.special import expit
from worldinjurycontest16 import OUT, compare, main


def study(
    rows,
    calls,
    d,
    r,
    z,
    u,
    a,
    b,
    ix,
    q,
    use,
    split,
    w,
    fold,
    model,
    design,
    direct,
    win,
    cause,
    side,
    lag,
    count,
    joint,
    y,
    mass,
    total,
    swap,
    *,
    extension=None,
):
    hit = np.full(len(q), 999)
    death = hit.copy()
    killer = np.full(len(q), -1)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for t in ix:
        lo, hi = np.searchsorted(log[:, 0], [r[t], r[t] + 1])
        _, stamp, src, dst, gun, kind, hp = log[lo:hi].T
        dt = stamp - z["t"][t]
        window = (dt > 16) & (dt <= 64)
        outgoing = (
            window
            & (src == z["i"][t])
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (dst >= 0)
            & (dst < 10)
            & (src // 5 != dst // 5)
        )
        hit[t] = dt[outgoing].min(initial=999)
        died = window & (dst == z["i"][t]) & (kind == 1)
        if died.any():
            assert died.sum() == 1
            death[t] = dt[died][0]
            if gun[died][0] and src[died][0] >= 0 and src[died][0] // 5 == z["j"][t] // 5:
                killer[t] = src[died][0]
    event = np.minimum(hit, death) <= 64
    tie = event & (hit == death)
    stop = death < hit
    earlier = hit < death
    post = earlier & (death <= 64)
    helper = stop & (killer >= 0) & (killer != z["j"])
    incoming = cause % 2 == 0
    identity = (cause == 2) & (a == killer[u]) & stop[u]
    np.testing.assert_allclose(total(identity), helper)
    truth = np.c_[earlier & ~post, post, stop & ~helper, helper, tie].astype(float)
    np.testing.assert_array_equal(truth.sum(1), event)
    edge = design[:, 4:36]

    def peak(col):
        val = np.zeros(len(q))
        np.maximum.at(val, u, col * incoming)
        return val

    exposure = total(edge[:, 10] * incoming)
    shooter = total(edge[:, 15] * (cause == 0))
    state = np.c_[
        np.ones(len(q)),
        shooter,
        shooter <= 0.3,
        exposure,
        peak(edge[:, 13]),
        peak(edge[:, 28]),
        total(edge[:, 25] * incoming),
        peak(edge[:, 2]),
    ]
    full = np.c_[state, direct[:, 1:]]
    direct = full

    if extension is not None:
        return extension(rows, calls, d, r, ix, q, use, split, w, fold, model, direct, win, side, np.c_[truth, ~event])

    def prob(x, target, subset):
        co = model(x, 0.998 * target + 0.001, q, w * subset)[fold]
        return expit((x * co).sum(1))

    any_p = prob(full, event, True)
    tie_p = (w @ tie) / (w @ event)
    simultaneous = any_p * tie_p[fold]
    remaining = any_p - simultaneous
    helper_p = prob(full, helper, stop)
    after_p = prob(full, post, earlier)
    key = (shooter > 0.3).astype(int) + (shooter > 0.6).astype(int) + 3 * exposure.clip(0, 2).astype(int)
    group = np.eye(9)[key]
    matched = ((w @ (group * stop[:, None]) + 1) / (w @ (group * (event & ~tie)[:, None]) + 2))[fold, key]
    bank = dict(matched=matched, state=prob(state, stop, event & ~tie), full=prob(full, stop, event & ~tie))

    def compose(p):
        first = remaining * (1 - p)
        killed = remaining * p
        return np.c_[first * (1 - after_p), first * after_p, killed * (1 - helper_p), killed * helper_p, simultaneous]

    def collapse(p):
        return np.c_[p[:, :2].sum(1), p[:, 2:4].sum(1), p[:, 4]]

    def loss(p):
        return ((p - win) ** 2)[:, None]

    target = 0.998 * win + 0.001

    def price(obs):
        n = obs.shape[1]
        co = model(np.c_[direct, obs * side[:, None]], target, q, w)[fold]
        raw = (direct * co[:, :-n]).sum(1)
        delta = expit(raw[:, None] + side[:, None] * co[:, -n:]) - expit(raw)[:, None]
        return lambda p: loss(expit(raw) + (delta * p).sum(1))

    value = price(truth)
    winners = dict(direct=loss(expit((direct * model(direct, target, q, w)[fold]).sum(1))))
    scores = {}
    for name, p in bank.items():
        pred = compose(p)
        np.testing.assert_allclose(pred.sum(1), any_p)
        err = pred - truth
        scores[name] = np.c_[
            (collapse(err) ** 2).sum(1) + (any_p - event) ** 2,
            (err[:, 2] + err[:, 3]) ** 2,
            err[:, 3] ** 2,
            err[:, 1] ** 2,
        ]
        winners[name] = value(pred)
        if name == "full":
            winners["order"] = price(collapse(truth))(collapse(pred))
            death_p = pred[:, 1:].sum(1)
            winners["death"] = price((death <= 64)[:, None])(death_p[:, None])
            winners["single"] = price((death <= 64)[:, None])(prob(full, death <= 64, True)[:, None])
        for role, actual, chance, clock in [
            ("stop", stop, pred[:, 2:4].sum(1), death),
            ("helper", helper, pred[:, 3], death),
            ("post", post, pred[:, 1], death),
        ]:
            for cutoff in [0.1, 0.25]:
                take = use & (chance >= cutoff)
                ok = take & actual
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        role=role,
                        threshold=cutoff,
                        reads=use.sum(),
                        ties=(use & tie).sum(),
                        neither=(use & ~event).sum(),
                        events=(use & actual).sum(),
                        expected=chance[use].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~actual).sum(),
                        forecast=chance[take].sum(),
                        half=(ok & (clock >= 48)).sum(),
                    )
                )
    tests = [("full", "matched"), ("full", "state")]
    compare(rows, d, r, use, 16, "race", split, scores, tests, ["order", "stop", "helper", "post"])
    compare(
        rows,
        d,
        r,
        use,
        16,
        "value",
        split,
        winners,
        tests
        + [("full", name) for name in ["order", "death", "single", "direct"]]
        + [("death", "single"), ("single", "direct")],
        ["winner"],
    )
    print(calls[-3], flush=True)


if __name__ == "__main__":
    main(study, "worldinjurystopper16")
