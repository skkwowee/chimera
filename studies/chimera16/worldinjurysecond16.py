"""First outside shooter, next outside kill and conditional round value. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldinjuryorder16 import OUT
from worldinjuryoutside16 import compare, fit, main, study


def second(roster, first, lead, keep):
    z = roster["z"]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    out = np.zeros(first.shape, float)
    time = np.zeros(len(first))
    for k in np.flatnonzero(keep & (lead > 0)):
        r = z["r"][k]
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, stamp, a, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - z["t"][k]
        ok = (dt > lead[k]) & (dt <= 64) & (gun == 1) & (kind == 1) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        for j in (z["i"][k], z["j"][k]):
            ok &= (a != j) & (b != j)
        if ok.any():
            time[k] = dt[ok].min()
            mask = ok & (dt == time[k])
            out[k, a[mask], b[mask]] = 1
            out[k] /= out[k].sum()
    return out, time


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
):
    if "second" not in roster:
        roster["second"] = second(roster, first, lead, keep)
    later, time = roster["second"]
    target = later[u, s, v]
    np.testing.assert_allclose(total(target), time > 0)
    unique = first.sum((1, 2)) == 1
    first_s, first_v = first.reshape(len(r), -1).argmax(1) // 10, first.reshape(len(r), -1).argmax(1) % 10
    valid = unique[u] & (s != first_v[u]) & (v != first_v[u])
    assert not target[unique[u] & ~valid].any()
    ids, h = np.unique(u[valid], return_inverse=True)
    relative = np.c_[s == first_s[u], v == first_s[u]]
    train = np.c_[features, relative][valid]
    co = np.vstack([fit(train, target[valid], h, w[b : b + 4, ids], True, pen=30) for b in range(0, len(w), 4)])
    rate = np.exp((features * co[fold[u], :-2]).sum(1))
    # Each predicted first edge removes one player. Sum remaining rates by shooter side.
    key = 10 * u + s

    def pool(z):
        return np.bincount(key, z, minlength=10 * len(r))

    sent = pool(rate)
    recv = pool(rate[rev])
    team = sent.reshape(-1, 2, 5).sum(2)
    repeat = (sent[key] - rate).clip(0)
    revenge = (recv[key] - rate[rev]).clip(0)
    same = (team[u, s // 5] - recv[10 * u + v] - repeat).clip(0)
    other = (team[u, v // 5] - sent[10 * u + v] - revenge).clip(0)
    raw = np.c_[repeat * np.exp(co[fold[u], -2]), revenge * np.exp(co[fold[u], -1]), same, other]
    branch = raw / (1 + raw.sum(1, keepdims=True))
    np.testing.assert_allclose(branch[external[u].sum(1) <= 2], 0, atol=1e-9)
    observed_roles = np.column_stack(
        [
            total(target * flag)
            for flag in [
                s == first_s[u],
                v == first_s[u],
                (s // 5 == first_s[u] // 5) & (s != first_s[u]),
                (s // 5 != first_s[u] // 5) & (v != first_s[u]),
            ]
        ]
    )
    np.testing.assert_allclose(observed_roles.sum(1)[unique], (time > 0)[unique])
    scores = {}
    for name, prob in [("real", p), ("swap", p[swap])]:
        mass = np.column_stack([total(prob * a) for a in branch.T])
        err = mass - observed_roles
        scores[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err.sum(1) ** 2, err[:, :2] ** 2]
        for role, ix in [("any", slice(None)), ("repeat", slice(0, 1)), ("revenge", slice(1, 2))]:
            chance = mass[:, ix].sum(1)
            actual = observed_roles[:, ix].sum(1)
            clean = use & (first.sum((1, 2)) <= 1) & ((later > 0).sum((1, 2)) <= 1)
            take = clean & (chance >= 0.05)
            ok = take & (actual == 1)
            audit.append(
                dict(
                    split=split,
                    model=name,
                    role=role,
                    reads=clean.sum(),
                    actual=actual[clean].sum(),
                    expected=chance[clean].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    forecast=chance[take].sum(),
                    half=(ok & (time >= 32)).sum(),
                )
            )
    compare(
        rows,
        d,
        r,
        use & (first.sum((1, 2)) <= 1),
        0,
        "next",
        split,
        scores,
        [("real", "swap")],
        ["joint", "any", "repeat", "revenge"],
    )

    # One tied first tick uses fractional first outcomes, and no attributed continuation.
    def price(flags, mode):
        first_columns = side[:, None] * flags
        obs = np.column_stack([total(truth * a) for a in first_columns.T])
        direction = np.array([1, -1, 1, -1])
        if mode:
            extra = observed_roles * unique[:, None] * np.where(first_s < 5, 1, -1)[:, None] * direction
            obs = np.c_[obs, extra if mode == 2 else extra.sum(1)]
        coeff = coef(np.c_[matched, observed, obs], y)
        m = matched.shape[1]
        val = (matched * coeff[:, :m]).sum(1)[:, None] + fn * coeff[:, m, None]
        null = (expit(val) * focal).sum(1)
        start = val[u] + (first_columns * coeff[u, m + 1 : m + 1 + flags.shape[1]]).sum(1)[:, None]

        def value(x):
            return (expit(x) * focal[u]).sum(1)

        first_value = value(start)
        result = first_value - null[u]
        if mode:
            for k, sgn in enumerate(direction):
                col = -1 if mode == 1 else k - 4
                result += branch[:, k] * (value(start + (sgn * side * coeff[u, col])[:, None]) - first_value)
        return lambda prob: null + total(prob * result)

    one = np.ones(len(u))
    victim = np.c_[one, features[:, 8:10]]
    both = np.c_[victim, features[:, 3:5]]
    for name, flags, mode in [
        ("side", one[:, None], 0),
        ("victim", victim, 0),
        ("resource", both, 0),
        ("second", both, 1),
        ("roles", both, 2),
    ]:
        calc = price(flags, mode)
        predictions[name] = calc(p)
        predictions[name + "Swap"] = calc(p[swap])
    np.testing.assert_allclose(predictions["victim"], predictions["victimSwap"], atol=1e-9)
    tests = [
        ("side", "direct"),
        ("victim", "side"),
        ("resource", "victim"),
        ("second", "resource"),
        ("roles", "second"),
        ("roles", "direct"),
        ("roles", "side"),
    ] + [(k, k + "Swap") for k in ["resource", "second", "roles"]]
    compare(
        rows,
        d,
        r,
        use,
        0,
        "price",
        split,
        {k: ((b - y) ** 2)[:, None] for k, b in predictions.items()},
        tests,
        ["winner"],
    )
    print(split, audit[-6], flush=True)


if __name__ == "__main__":
    main(partial(study, extension=run), "worldinjurysecond16")
