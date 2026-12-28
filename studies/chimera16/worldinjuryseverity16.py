"""First-hit target health distribution with the directed race frozen. Development only."""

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
    k = np.searchsorted(z["off"], 16)
    assert z["off"][k] == 16
    x = z["x"][:, k]
    hp = x[u, b, 5]
    assert (hp > 0).all()
    active = y > 0
    dead = np.zeros(len(u), bool)
    low = np.zeros(len(u), bool)
    audit = np.zeros((len(u), 10), bool)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for e in np.flatnonzero(active):
        t = u[e]
        lo, hi = np.searchsorted(log[:, 0], [r[t], r[t] + 1])
        _, stamp, src, dst, gun, kind, hurt = log[lo:hi].T
        dt = stamp - z["t"][t]
        same = dt == lag[t]
        damage = (dst == b[e]) & (kind == 0) & (hurt > 0) & (dt > 16) & (dt <= lag[t])
        exact = damage & same & (src == a[e]) & (gun == 1)
        assert exact.any()
        other = (damage & same & ~exact).any()
        death = (dst == b[e]) & (kind == 1) & same
        dead[e] = death.any()
        residual = max(0, hp[e] - hurt[damage].sum())
        low[e] = not dead[e] and residual <= 30
        snap = np.searchsorted(z["off"], lag[t])
        check = z["off"][snap] == lag[t]
        mismatch = check and z["x"][t, snap, b[e], 5] != residual
        observed = z["x"][t, snap, b[e], 5]
        audit[e] = [
            other,
            dead[e] and not (death & (src == a[e]) & (gun == 1)).any(),
            (residual == 0) != dead[e],
            check,
            mismatch,
            (damage & ~same).any(),
            mismatch and dead[e],
            mismatch and observed == hp[e],
            mismatch and (observed <= 30) != (residual <= 30),
            mismatch and not dead[e] and (observed <= 30) != (residual <= 30),
        ]
    clean = (
        use
        & (total(audit[:, 4] * y) == 0)
        & (total(audit[:, 1] * y) == 0)
        & (count <= 1)
        & (total(audit[:, 0] * y) == 0)
        & (total(audit[:, 2] * y) == 0)
    )
    label = np.c_[dead, low, ~(dead | low)]
    truth = y[:, None] * label
    extra = np.c_[x[u, b, 6] / 100, hp <= 30, hp <= 60, hp == 100]
    rich = np.c_[direct, np.column_stack([mass(side[u] * col) for col in extra.T])]

    def predict(features):
        rates = []
        for j in (0, 1):
            take = active if j == 0 else active & ~dead
            co = model(features[take], label[take, j].astype(float), np.arange(take.sum()), w[:, u[take]] * y[take])
            rates.append(expit((features * co[fold[u]]).sum(1)))
        death, weak = rates
        return np.c_[death, (1 - death) * weak, (1 - death) * (1 - weak)]

    trainmass = np.stack([w @ mass(col) for col in truth.T], axis=2)
    fixed = (trainmass / trainmass.sum(2, keepdims=True))[fold[u], cause]
    health = predict(np.c_[design[:, :4], hp / 100, extra])
    full = predict(np.c_[design, extra])

    def pack(p):
        return np.column_stack([mass(col) for col in p.T])

    def binary(p):
        return np.c_[mass(p[:, 0]), mass(p[:, 1:].sum(1))]

    target = 0.998 * win + 0.001

    def price(obs):
        n = obs.shape[1]
        co = model(np.c_[rich, obs * side[:, None]], target, q, w)[fold]
        raw = (rich * co[:, :-n]).sum(1)
        delta = expit(raw[:, None] + side[:, None] * co[:, -n:]) - expit(raw)[:, None]
        return lambda p: expit(raw) + (delta * p).sum(1)

    def loss(p):
        return ((p - win) ** 2)[:, None]

    winners = dict(
        cause=loss(price(mass(y))(mass(joint))),
        direct=loss(expit((rich * model(rich, target, q, w)[fold]).sum(1))),
        prior=loss(expit((direct * model(direct, target, q, w)[fold]).sum(1))),
    )
    value = price(pack(truth))
    scores = {}
    for name, rate in dict(fixed=fixed, health=health, full=full, peer=full[swap]).items():
        p = joint[:, None] * rate
        np.testing.assert_allclose(p.sum(1), joint, atol=1e-9)
        err = p - truth
        scores[name] = np.c_[
            total((err**2).sum(1)) + total(joint - y) ** 2, np.column_stack([total(col) ** 2 for col in err.T])
        ]
        winners[name] = loss(value(pack(p)))
        if name == "full":
            winners["lethal"] = loss(price(binary(truth))(binary(p)))
        for cutoff in [0.1, 0.25]:
            peak = np.zeros(len(q))
            np.maximum.at(peak, u, p[:, 0])
            pick = np.full(len(q), len(u))
            sel = p[:, 0] == peak[u]
            np.minimum.at(pick, u[sel], np.flatnonzero(sel))
            take = clean & (peak >= cutoff)
            ok = take & (np.r_[truth[:, 0], 0][pick] == 1)
            checks = audit[active & use[u]].sum(0)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    eligible=clean.sum(),
                    events=total(truth[:, 0])[clean].sum(),
                    expected=total(p[:, 0])[clean].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    forecast=peak[take].sum(),
                    half=(ok & (lag >= 48)).sum(),
                    other=checks[0],
                    different_killer=checks[1],
                    zero_mismatch=checks[2],
                    snapshots=checks[3],
                    hp_mismatch=checks[4],
                    prior_damage=checks[5],
                    dead_mismatch=checks[6],
                    unchanged=checks[7],
                    cross=checks[8],
                    live_cross=checks[9],
                )
            )
    tests = [("full", k) for k in ["fixed", "health", "peer"]] + [("health", "fixed")]
    for mask, scope in [(use, "all"), (clean, "clean")]:
        compare(rows, d, r, mask, 16, scope, split, scores, tests, ["joint", "dead", "low", "high"])
    compare(
        rows,
        d,
        r,
        use,
        16,
        "value",
        split,
        winners,
        tests + [("full", "cause"), ("full", "direct"), ("lethal", "cause"), ("full", "lethal"), ("direct", "prior")],
        ["winner"],
    )
    print(calls[-3], flush=True)


if __name__ == "__main__":
    main(study, "worldinjuryseverity16")
