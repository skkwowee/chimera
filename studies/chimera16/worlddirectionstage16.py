"""Separate occurrence, opponent, opener involvement and kill direction. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldshared16 import compare, main, study


def evaluate(
    rows,
    calls,
    t,
    ix,
    k,
    ally,
    foe,
    now,
    path,
    bank,
    d,
    r,
    q,
    u,
    use,
    split,
    train,
    fold,
    model,
    y,
    truth,
    lag,
    win,
    raw,
    delta,
    winners,
    *,
    extension=None,
):
    n = len(q)

    def estimate(name):
        z = bank[name]
        rate = np.exp((z * model(z, y, u)[fold[u]]).sum(1)).reshape(n, 4, 4)
        return rate / (1 + rate.sum((1, 2))[:, None, None])

    def parts(p):
        m = p.sum((1, 2))
        f = p.sum(1)
        pair = p.reshape(n, 2, 2, 4).sum(2)
        return m, f / m[:, None], pair / f[:, None, :], p[:, ::2] / pair

    def assemble(m, f, role, prob):
        return (
            m[:, None, None, None] * f[:, None, None, :] * role[:, :, None, :] * np.stack([prob, 1 - prob], 2)
        ).reshape(n, 4, 4)

    current = estimate("current")
    project = estimate("project")
    m, f, role, prob = parts(project)
    _, fc, rc, pc = parts(current)
    np.testing.assert_allclose(assemble(m, f, role, prob), project)
    real = truth.reshape(n, 2, 2, 4)
    pair = real.sum(2)
    obs = truth.sum((1, 2))
    x = t["now"][ix]
    team = x[q[:, None], ally]
    enemy = x[q[:, None], foe]
    loc = x[q, k]
    # Use the nearest teammate to each enemy as a proxy, never the observed killer.
    distance = np.linalg.norm(team[:, :, None, :3] - enemy[:, None, :, :3], axis=3)
    nearest = team[q[:, None], distance.argmin(1)]
    actor = np.stack([np.broadcast_to(loc[:, None, :], enemy.shape), nearest], 1)

    def covariates(enemy):
        gap = actor - enemy[:, None]
        return np.stack(
            [
                np.ones_like(gap[..., 0]),
                np.broadcast_to(np.arange(2)[None, :, None], gap.shape[:3]),
                gap[..., 5] / 100,
                gap[..., 6] / 100,
                gap[..., 7] / 4500,
                gap[..., 8].clip(-30, 30) / 30,
                gap[..., 14].clip(-1, 1),
                np.linalg.norm(gap[..., :3], axis=3) / 1000,
            ],
            axis=3,
        )

    base = covariates(enemy)

    def angles(mat):
        return np.stack([mat[:, :, [1, 2]].transpose(0, 2, 1), mat[:, :, [0, 3]].transpose(0, 2, 1)], 3).astype(float)

    view = np.concatenate([angles(now[:, :, :4]), angles(now[:, :, 4:])], 3)
    future = angles(path)

    def direction(features):
        observed = pair.astype(bool)
        idx = np.where(observed)[0]
        label = real[:, :, 0][observed]
        co = model(features[observed], 0.998 * label + 0.001, np.arange(len(idx)), train[:, idx])
        return expit((features * co[fold, None, None, :]).sum(3))

    def add(*xs):
        return np.concatenate(xs, axis=3)

    pbank = dict(
        current=current,
        project=project,
        staticFoe=assemble(m, fc, role, prob),
        staticRole=assemble(m, f, rc, prob),
        staticDir=assemble(m, f, role, pc),
    )
    for name, features in dict(
        health=base,
        aim=add(base, view),
        rich=add(base, view, future),
        wrong=add(base, np.roll(view, 1, axis=2), np.roll(future, 1, axis=2)),
    ).items():
        pbank[name] = assemble(m, f, role, direction(features))
    if extension is not None:
        return extension(
            rows,
            calls,
            t,
            ix,
            k,
            ally,
            foe,
            d,
            r,
            q,
            use,
            split,
            train,
            fold,
            model,
            truth,
            lag,
            win,
            raw,
            delta,
            winners,
            pbank["rich"],
            distance,
        )
    scores = {}
    for name, p in pbank.items():
        amount, opponent, group, chance = parts(p)
        if name in ["health", "aim", "rich", "wrong", "staticDir"]:
            np.testing.assert_allclose(p[:, ::2] + p[:, 1::2], project[:, ::2] + project[:, 1::2])
        event = -obs * np.log(amount) - (1 - obs) * np.log1p(-amount)
        which = -(truth.sum(1) * np.log(opponent)).sum(1)
        who = -(pair * np.log(group)).sum((1, 2))
        outcome = -(real[:, :, 0] * np.log(chance) + real[:, :, 1] * np.log1p(-chance)).sum((1, 2))
        nll = -(truth * np.log(p)).sum((1, 2)) - (1 - obs) * np.log1p(-amount)
        np.testing.assert_allclose(nll, event + which + who + outcome, atol=1e-8)
        err = p - truth
        scores[name] = np.c_[
            nll, event, which, who, outcome, (err**2).sum((1, 2)) + (amount - obs) ** 2, err[:, 1::2].sum((1, 2)) ** 2
        ]
        winners[name] = ((expit(raw) + (p.sum(2) * delta).sum(1) - win) ** 2)[:, None]
        peak = p[:, 1].max(1)
        for cutoff in [0.1, 0.25]:
            take = use & (peak >= cutoff)
            ok = take & (truth[q, 1, p[:, 1].argmax(1)] == 1)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    events=obs[use].sum(),
                    trades=truth[use, 1].sum(),
                    expected=p[use, 1].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    forecast=peak[take].sum(),
                    half=(ok & (lag >= 96)).sum(),
                )
            )
    tests = (
        [("project", name) for name in ["current", "staticFoe", "staticRole", "staticDir"]]
        + [("rich", name) for name in ["project", "health", "aim", "wrong"]]
        + [("aim", "health")]
    )
    compare(
        rows,
        d,
        r,
        use,
        64,
        "stages",
        split,
        scores,
        tests,
        ["nll", "occurrence", "opponent", "group", "direction", "joint", "equal"],
    )
    compare(rows, d, r, use, 64, "value", split, winners, tests + [("rich", "direct"), ("rich", "motion")], ["winner"])
    print(split, calls[-3], flush=True)


if __name__ == "__main__":
    main(partial(study, analysis=evaluate, prefix="worlddirectionstage16"))
