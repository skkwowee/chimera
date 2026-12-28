"""Conditional first damage time given a forecast edge. Development only."""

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
):
    ages = np.zeros((len(q), 10, 3))
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k in ix:
        lo, hi = np.searchsorted(log[:, 0], [r[k], r[k] + 1])
        _, stamp, src, _, gun, kind, _ = log[lo:hi].T
        age = z["t"][k] + 16 - stamp
        ok = (age >= 0) & (age < 32) & (gun == 1) & (kind == 2) & (src >= 0) & (src < 10)
        for player in np.unique(src[ok]):
            shot = np.sort(age[ok & (src == player)])
            ages[k, player] = [
                np.exp(-shot[0] / 8),
                len(shot) / 5,
                np.exp(-(shot[1] - shot[0]) / 8) if len(shot) > 1 else 0,
            ]
    fire = np.c_[ages[u, a], ages[u, b]]
    direct = np.c_[direct, np.column_stack([mass(col * side[u])[:, [0, 2]] for col in fire.T])]
    bins = (lag > 32).astype(int) + (lag > 48)
    label = np.eye(3)[bins[u]]
    truth = label * y[:, None]
    active = y > 0

    def conditional(x):
        rates = []
        for cut in (0, 1):
            take = active & (bins[u] >= cut)
            co = model(x[take], label[take, cut], np.arange(take.sum()), w[:, u[take]] * y[take])
            rates.append(expit((x * co[fold[u]]).sum(1)))
        early, mid = rates
        return np.c_[early, (1 - early) * mid, (1 - early) * (1 - mid)]

    trainmass = np.stack([w @ mass(col) for col in truth.T], axis=2)
    assert (trainmass.sum(2) > 0).all()
    rate = trainmass / trainmass.sum(2, keepdims=True)
    fixed = rate[fold[u], cause]
    state = conditional(design)
    full = conditional(np.c_[design, fire])

    def pack(mat):
        return np.column_stack([mass(col) for col in mat.T])

    target = 0.998 * win + 0.001

    def value(observed):
        n = observed.shape[1]
        co = model(np.c_[direct, observed * side[:, None]], target, q, w)[fold]
        raw = (direct * co[:, :-n]).sum(1)
        delta = expit(raw[:, None] + side[:, None] * co[:, -n:]) - expit(raw)[:, None]
        return lambda p: expit(raw) + (delta * p).sum(1)

    price = value(pack(truth))

    def loss(pred):
        return ((pred - win) ** 2)[:, None]

    winners = dict(
        direct=loss(expit((model(direct, target, q, w)[fold] * direct).sum(1))), cause=loss(value(mass(y))(mass(joint)))
    )
    scores = {}
    for name, timing in dict(fixed=fixed, state=state, full=full, peer=full[swap]).items():
        p = timing * joint[:, None]
        np.testing.assert_allclose(p.sum(1), joint, atol=1e-9)
        err = p - truth
        marginal = np.column_stack([total(col) for col in err.T])
        scores[name] = np.c_[total((err**2).sum(1)) + marginal.sum(1) ** 2, marginal**2]
        winners[name] = loss(price(pack(p)))
        for k in range(3):
            peak = np.zeros(len(q))
            np.maximum.at(peak, u, p[:, k])
            sel = p[:, k] == peak[u]
            pick = np.full(len(q), len(u))
            np.minimum.at(pick, u[sel], np.flatnonzero(sel))
            for cutoff in [0.05, 0.2]:
                take = use & (count <= 1) & (peak >= cutoff)
                ok = take & (np.r_[truth[:, k], 0][pick] == 1)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        window=k,
                        threshold=cutoff,
                        reads=use.sum(),
                        events=total(truth[:, k])[use].sum(),
                        expected=total(p[:, k])[use].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=peak[take].sum(),
                        half=(ok & (lag >= 48)).sum(),
                    )
                )
    tests = [("full", x) for x in ["fixed", "state", "peer"]]
    compare(rows, d, r, use, 16, "timing", split, scores, tests, ["joint", "early", "middle", "late"])
    compare(
        rows,
        d,
        r,
        use,
        16,
        "value",
        split,
        winners,
        tests + [("full", "cause"), ("full", "direct"), ("cause", "direct")],
        ["winner"],
    )
    print(split, rows[-2], flush=True)


if __name__ == "__main__":
    main(study, "worldinjurytiming16")
