"""Which opponent takes the original shooter's next gun damage? Development only."""

import numpy as np
from scipy.special import expit
from worldinjurycontest16 import OUT, compare, fit, main, rotate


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
):
    out = cause % 2 == 1
    u, a, b = u[out], a[out], b[out]
    ix, h = np.unique(u, return_inverse=True)

    def sums(values):
        return np.bincount(u, values, minlength=len(q))

    history = np.zeros((len(q), 10, 3))
    truth = np.zeros((len(q), 10))
    lead = np.zeros(len(q))
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k in ix:
        lo, hi = np.searchsorted(log[:, 0], [r[k], r[k] + 1])
        _, stamp, src, dst, gun, kind, hp = log[lo:hi].T
        dt = stamp - z["t"][k]
        valid = (
            (src == z["i"][k]) & (dst >= 0) & (dst < 10) & (src // 5 != dst // 5) & (kind == 0) & (gun == 1) & (hp > 0)
        )
        past = valid & (dt >= 0) & (dt <= 16)
        assert past.any()
        last = dt[past].max()
        history[k, dst[past & (dt == last)], 0] = 1
        np.add.at(history[k, :, 1], dst[past], 1)
        np.add.at(history[k, :, 2], dst[past], hp[past] / 100)
        future = valid & (dt > 16) & (dt <= 64)
        if future.any():
            lead[k] = dt[future].min()
            truth[k, dst[future & (dt == lead[k])]] = 1
    num = truth.sum(1)
    label = truth[u, b] / num[u].clip(1)
    np.testing.assert_allclose(sums(label), lead > 0)
    orig = b == z["j"][u]
    hist = history[u, b]
    other = history[:, :, 1].sum(1) > history[q, z["j"], 1]
    edge = design[out, 4:36]
    assert edge.shape[1] == 32
    health = edge[:, 15]
    current = edge[:, 10]
    multiple = sums(current) >= 2
    base = np.c_[edge, health <= 0.30]
    origin = np.c_[base, orig]
    latest = np.c_[base, hist[:, 0]]
    rich = np.c_[origin, hist, hist[:, 0] * (health <= 0.30)]
    wrong = np.c_[origin, hist[rotate(u)], hist[rotate(u), 0] * (health <= 0.30)]
    co = model(np.c_[np.ones(len(u)), rich], label, h, w[:, ix])
    rate = np.exp((np.c_[np.ones(len(u)), rich] * co[fold[u]]).sum(1))
    amount = sums(rate) / (1 + sums(rate))

    def choice(x):
        weights = w[:, ix] * (lead[ix] > 0)
        co = np.vstack([fit(x, label, h, weights[k : k + 4], False, pen=30) for k in range(0, len(weights), 4)])
        rate = np.exp((x * co[fold[u]]).sum(1))
        return rate / sums(rate)[u]

    def pack(p):
        return np.c_[sums(p * orig), sums(p * ~orig)]

    direct = np.c_[direct, np.column_stack([pack(col * side[u]) for col in rich[:, 32:].T])]
    target = 0.998 * win + 0.001

    def loss(p):
        return ((p - win) ** 2)[:, None]

    def value(obs):
        n = obs.shape[1]
        co = model(np.c_[direct, obs * side[:, None]], target, q, w)[fold]
        raw = (direct * co[:, :-n]).sum(1)
        delta = expit(raw[:, None] + side[:, None] * co[:, -n:]) - expit(raw)[:, None]
        return lambda m: loss(expit(raw) + (delta * m).sum(1))

    winners = dict(
        direct=loss(expit((direct * model(direct, target, q, w)[fold]).sum(1))),
        any=value((lead > 0)[:, None])(amount[:, None]),
    )
    price = value(pack(label))
    scores = {}
    for name, x in dict(state=base, original=origin, last=latest, full=rich, wrong=wrong).items():
        prob = choice(x)
        p = prob * amount[u]
        np.testing.assert_allclose(sums(p), amount, atol=1e-9)
        err = p - label
        scores[name] = np.c_[
            sums(err**2) + sums(err) ** 2, sums(err * ~orig) ** 2, -sums(label * np.log(prob.clip(1e-12)))
        ]
        winners[name] = price(pack(p))
        peak = np.zeros(len(q))
        np.maximum.at(peak, u, p * ~orig)
        pick = np.full(len(q), len(u))
        sel = (p == peak[u]) & ~orig
        np.minimum.at(pick, u[sel], np.flatnonzero(sel))
        for cutoff in [0.05, 0.2]:
            take = use & (num <= 1) & (peak >= cutoff)
            ok = take & (np.r_[label, 0][pick] == 1)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    ties=(use & (num > 1)).sum(),
                    prior_other=(use & other).sum(),
                    events=(use & (num > 0)).sum(),
                    switches=sums(label * ~orig)[use].sum(),
                    expected=sums(p * ~orig)[use].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    forecast=peak[take].sum(),
                    half=(ok & (lead >= 48)).sum(),
                )
            )
    tests = [("full", k) for k in ["state", "original", "last", "wrong"]] + [
        ("original", "state"),
        ("last", "original"),
    ]
    for scope, mask in [("all", use), ("untouched", use & ~other), ("multiple", use & multiple)]:
        compare(
            rows, d, r, mask, 16, scope, split, {k: v[:, :2] for k, v in scores.items()}, tests, ["target", "switch"]
        )
        compare(
            rows, d, r, mask & (lead > 0), 16, scope, split, {k: v[:, 2:] for k, v in scores.items()}, tests, ["nll"]
        )
    compare(rows, d, r, use, 16, "value", split, winners, tests + [("full", "direct"), ("full", "any")], ["winner"])
    print(split, calls[-3], flush=True)


if __name__ == "__main__":
    main(study, "worldinjuryswitch16")
