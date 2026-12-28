"""Which of the opener's four teammates participates in the next kill? Development only."""

from functools import partial

import numpy as np
from scipy.special import expit, softmax
from worlddirectionstage16 import compare, evaluate, main, study
from worldregroup16 import fit


def assign(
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
    rich,
    distance,
    *,
    extension=None,
):
    tags = t["tags"][ix]
    actual = truth[:, 2:].sum((1, 2)) > 0
    who = np.where(truth[:, 2].sum(1) > 0, tags[:, 0], tags[:, 1])
    match = ally == who[:, None]
    assert (match[actual].sum(1) == 1).all()
    obs = truth[:, 2:, :, None] * match[:, None, None, :]
    np.testing.assert_array_equal(obs.sum(3), truth[:, 2:])
    n = len(r)
    x = t["now"][ix]
    team = x[q[:, None], ally]
    enemy = x[q[:, None], foe]
    gap = team[:, None] - enemy[:, :, None]
    dist = distance.transpose(0, 2, 1)
    np.testing.assert_allclose(dist, np.linalg.norm(gap[..., :3], axis=3))
    near = np.exp(-dist / 600)
    resource = np.stack(
        [
            gap[..., 5] / 100,
            gap[..., 6] / 100,
            gap[..., 7] / 4500,
            gap[..., 8].clip(-30, 30) / 30,
            gap[..., 14].clip(-1, 1),
            dist / 1000,
        ],
        3,
    )

    def pair(mat):
        fw = mat[q[:, None, None], ally[:, None, :], foe[:, :, None]]
        bw = mat[q[:, None, None], foe[:, :, None], ally[:, None, :]]
        return np.stack([fw, bw], 3).astype(float)

    clear = t["wall"][ix] & ~t["smoke"][ix] & (x[:, :, 14, None] < 0.1)
    view = pair(clear)
    aim = pair(clear * np.exp(-t["angle"][ix] / 16))

    def project(mode):
        grid = np.zeros_like(t["wall"])
        grid[t["e"], t["i"], t["j"]] = t["options"][:, mode, :, 2].any(1)
        return pair(grid[ix])

    def join(*args):
        return np.concatenate(args, axis=3)

    sight = join(resource, near[..., None], view, aim)
    full = join(sight, project(0))
    if extension is not None:
        return extension(
            rows, calls, t, ix, k, q, team, enemy, full, d, r, use, split, train, fold, model, truth, win, rich
        )
    h, j = np.where(obs.sum((1, 3)) > 0)
    labels = obs.sum(1)[h, j]

    def rank(z):
        design = z[h, j].reshape(len(h) * 4, -1)
        co = np.vstack(
            [
                fit(
                    design,
                    labels.ravel(),
                    np.repeat(np.arange(len(h)), 4),
                    train[l : l + 4, h].astype(float),
                    False,
                    pen=30,
                )
                for l in range(0, len(train), 4)
            ]
        )
        return softmax((z * co[fold, None, None, :]).sum(3), axis=2)

    pred = rank(full)
    nearest = np.eye(4)[dist.argmin(2)]

    def direction(z):
        a, b, c = np.where(obs.sum(1) > 0)
        feat = join(np.ones_like(near[..., None]), z)
        co = model(feat[a, b, c], 0.998 * obs[a, 0, b, c] + 0.001, np.arange(len(a)), train[:, a])
        return expit((feat * co[fold, None, None, :]).sum(3))

    chance = direction(full)
    simple = direction(resource)
    base = rich[:, 2:].sum(1)
    previous = rich[:, 2] / base

    def loss(val):
        return ((val - win) ** 2)[:, None]

    # Both winner heads receive identical resource and geometry summaries.
    summary = np.c_[
        np.ones(n),
        k < 5,
        t["clock"][ix] / 100,
        x[q, k, 5] / 100,
        x[q, k, 7] / 4500,
        full.mean((1, 2)),
        full.max((1, 2)),
    ]
    target = 0.998 * win + 0.001
    winners["summary"] = loss(expit((summary * model(summary, target, q)[fold]).sum(1)))
    co = model(np.c_[summary, truth.sum(2)], target, q)[fold]
    start = (co[:, :-4] * summary).sum(1)
    shift = expit(start[:, None] + co[:, -4:]) - expit(start)[:, None]
    scores = {}
    for name, weights, rate in [
        ("nearest", nearest, previous[:, :, None]),
        ("uniform", np.full_like(pred, 0.25), previous[:, :, None]),
        ("distance", rank(np.stack([near, dist / 1000], 3)), previous[:, :, None]),
        ("sight", rank(sight), previous[:, :, None]),
        ("peer", rank(join(sight, project(2))), previous[:, :, None]),
        ("fixed", pred, previous[:, :, None]),
        ("full", pred, chance),
        ("health", pred, simple),
        ("wrong", np.roll(pred, 1, axis=2), chance),
        ("nearDir", nearest, chance),
    ]:
        mass = base[:, :, None] * weights
        p = np.stack([mass * rate, mass * (1 - rate)], 1)
        np.testing.assert_allclose(p.sum((1, 3)), base, atol=1e-8)
        coarse = np.concatenate([rich[:, :2], p.sum(3)], axis=1)
        difference = coarse - truth
        null = difference.sum((1, 2)) ** 2
        assigned = p - obs
        scores[name] = np.c_[
            (assigned**2).sum((1, 2, 3)) + (difference[:, :2] ** 2).sum((1, 2)) + null,
            (difference**2).sum((1, 2)) + null,
            difference[:, 1::2].sum((1, 2)) ** 2,
            ((weights - obs.sum(1)) ** 2 * obs.sum((1, 3))[:, :, None]).sum((1, 2)),
        ]
        winners[name] = loss(expit(raw) + (coarse.sum(2) * delta).sum(1))
        if name in ("full", "fixed"):
            winners[name + "Summary"] = loss(expit(start) + (coarse.sum(2) * shift).sum(1))
        peak = p.reshape(n, -1).max(1)
        correct = obs.reshape(n, -1)[q, p.reshape(n, -1).argmax(1)] == 1
        hit = (weights.argmax(2) == obs.sum(1).argmax(2)) & (obs.sum((1, 3)) > 0)
        for cutoff in [0.1, 0.25]:
            take = use & (peak >= cutoff)
            ok = take & correct
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    events=(actual & use).sum(),
                    top=hit[use].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~correct).sum(),
                    forecast=peak[take].sum(),
                    half=(ok & (lag >= 96)).sum(),
                )
            )
    tests = [("fixed", name) for name in ["nearest", "uniform", "distance", "sight", "peer"]] + [
        ("full", name) for name in ["fixed", "health", "wrong", "nearDir"]
    ]
    compare(
        rows,
        d,
        r,
        use,
        64,
        "all",
        split,
        {k: v[:, :3] for k, v in scores.items()},
        tests,
        ["directed", "coarse", "equal"],
    )
    compare(
        rows,
        d,
        r,
        use & actual,
        64,
        "conditional",
        split,
        {k: v[:, 3:] for k, v in scores.items()},
        tests,
        ["assignment"],
    )
    compare(
        rows,
        d,
        r,
        use,
        64,
        "value",
        split,
        winners,
        tests[5:]
        + [("full", "direct"), ("full", "motion"), ("fullSummary", "summary"), ("fullSummary", "fixedSummary")],
        ["winner"],
    )
    print(split, calls[-7], flush=True)


if __name__ == "__main__":
    main(partial(study, analysis=partial(evaluate, extension=assign), prefix="worldallychoice16"))
