"""Estimate the next casualty by opposing player and role after an opening kill. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldregroup16 import OUT, compare, fit, folds, load_forecasts, main


def study(
    t,
    d,
    ix,
    first,
    r,
    k,
    q,
    ally,
    foe,
    movement,
    tags,
    win,
    *,
    extension=None,
    attribution=None,
    analysis=None,
    prefix="worldshared16",
):
    n = len(r)
    u = np.repeat(q, 16)
    role = np.tile(np.repeat(np.arange(4), 4), n)
    f = np.tile(foe, (1, 4)).ravel()
    a, b, lag = tags.T
    live = lag > 64
    category = np.select([a == k, b == k, a // 5 == k // 5], [0, 1, 2], default=3)
    victim = np.where(a // 5 == k // 5, b, a)
    y = (live[u] & (category[u] == role) & (victim[u] == f)).astype(float)

    def cube(x):
        return x.reshape(n, 4, 4)

    truth = cube(y)
    obs = truth.sum(2)
    np.testing.assert_array_equal(obs.sum(1), live)

    def exposure(ids):
        x = t["now"][ids]
        clear = t["wall"][ids] & ~t["smoke"][ids] & (x[:, :, 14, None] < 0.1)
        aim = clear * np.exp(-t["angle"][ids] / 16)

        def link(mat):
            return np.stack(
                [
                    mat[q[:, None], foe, k[:, None]],
                    mat[q[:, None], k[:, None], foe],
                    mat[q[:, None, None], ally[:, :, None], foe[:, None, :]].max(1),
                    mat[q[:, None, None], foe[:, :, None], ally[:, None, :]].max(2),
                ],
                axis=2,
            )

        return np.concatenate([link(clear), link(aim)], axis=2).astype(float)

    now = exposure(ix)
    old = exposure(first)

    def summary(x):
        return np.c_[
            x.mean(1), x.max(1), x[:, :, 0].sum(1) * x[:, :, 2].mean(1), x[:, :, 4].sum(1) * x[:, :, 6].mean(1)
        ]

    def overlap(x):
        return np.c_[
            ((x[:, :, 0] - x[:, :, 0].mean(1, keepdims=True)) * x[:, :, 2]).sum(1),
            ((x[:, :, 4] - x[:, :, 4].mean(1, keepdims=True)) * x[:, :, 6]).sum(1),
        ]

    print("shared sight reads", ((now[:, :, 0] * now[:, :, 2]).sum(1) > 0).sum(), flush=True)

    def projected(mode):
        mat = np.zeros_like(t["wall"])
        mat[t["e"], t["i"], t["j"]] = t["options"][:, mode, :, 2].any(1)
        mat = mat[ix]
        return np.stack(
            [
                mat[q[:, None], foe, k[:, None]],
                mat[q[:, None], k[:, None], foe],
                mat[q[:, None, None], ally[:, :, None], foe[:, None, :]].max(1),
                mat[q[:, None, None], foe[:, :, None], ally[:, None, :]].max(2),
            ],
            axis=2,
        )

    path = projected(0)
    opportunity = (path[:, :, 0] & path[:, :, 2]).any(1)

    def ahead(mat):
        z = np.tile(mat, (1, 4, 1)).reshape(-1, 4)
        return np.c_[z, z[np.arange(len(u)), np.array([1, 0, 2, 3])[role]], z[:, 0] * z[:, 2]]

    base = np.c_[movement, summary(now), summary(old)]
    direct = np.c_[base, overlap(now), overlap(old)]
    x = t["now"][ix]
    cues = np.log1p(t["cues"][ix, 0])
    near = np.exp(-np.linalg.norm(x[u, f, :3] - x[u, k[u], :3], axis=1) / 600)
    common = np.c_[
        np.ones(len(u)), np.eye(4)[role, 1:], base[u, 1:8], near, x[u, f, 5] / 100, x[u, f, 7] / 4500, cues[u, f]
    ]

    def design(shift, history):
        def pieces(e):
            aware = np.tile(e[:, :, [0, 1, 4, 5]], (1, 4, 1)).reshape(-1, 4)
            support = e[:, :, [2, 3, 6, 7]]
            if shift is None:
                support = np.broadcast_to(support.mean(1, keepdims=True), support.shape)
            else:
                support = np.roll(support, shift, axis=1)
            support = np.tile(support, (1, 4, 1)).reshape(-1, 4)
            pair = np.c_[aware, support]
            col = np.array([1, 0, 4, 5])[role]
            return np.c_[
                pair,
                pair[np.arange(len(u)), col],
                pair[np.arange(len(u)), col + 2],
                aware[:, 0] * support[:, 0],
                aware[:, 2] * support[:, 2],
            ]

        return np.c_[common, pieces(now), pieces(old)] if history else np.c_[common, pieces(now)]

    bank = dict(mean=design(None, True), current=design(0, False), full=design(0, True), wrong=design(1, True))
    for name, mode in [("project", 0), ("peer", 2), ("reverse", 1)]:
        bank[name] = np.c_[bank["current"], ahead(projected(mode))]
    tests = [("full", other) for other in ["mean", "current", "wrong"]]
    tests.extend([("project", other) for other in ["current", "peer", "reverse"]])
    extra = [("direct", "base"), ("full", "direct"), ("full", "motion")]
    if extension is not None:
        bank, tests, extra, direct, opportunity = extension(t, ix, k, q, ally, foe, bank, direct, ahead)
    rows = []
    calls = []
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        fold = test.argmax(0)

        def model(x, y, h, train=train):
            return np.vstack(
                [fit(x, y, h, train[l : l + 4].astype(float), True, pen=30) for l in range(0, len(train), 4)]
            )

        target = 0.998 * win + 0.001
        winners = {}
        for name, z in dict(base=base, direct=direct, motion=movement).items():
            winners[name] = ((expit((z * model(z, target, q)[fold]).sum(1)) - win) ** 2)[:, None]
        co = model(np.c_[direct, obs], target, q)[fold]
        raw = (direct * co[:, :-4]).sum(1)
        delta = expit(raw[:, None] + co[:, -4:]) - expit(raw)[:, None]
        if analysis is not None:
            analysis(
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
            )
            continue
        scores = {}
        for name, z in bank.items():
            rate = cube(np.exp((z * model(z, y, u)[fold[u]]).sum(1)))
            p = rate / (1 + rate.sum((1, 2))[:, None, None])
            err = p - truth
            totals = err.sum(2)
            null = totals.sum(1) ** 2
            scores[name] = np.c_[
                (err**2).sum((1, 2)) + null,
                (totals**2).sum(1) + null,
                totals[:, 1] ** 2,
                (totals[:, 1] + totals[:, 3]) ** 2,
                (err[:, 1] ** 2).sum(1) + totals[:, 1] ** 2,
                (err[:, 2] ** 2).sum(1) + totals[:, 2] ** 2,
            ]
            winners[name] = ((expit(raw) + (p.sum(2) * delta).sum(1) - win) ** 2)[:, None]
            for cutoff in [0.10, 0.25]:
                peak = p[:, 1].max(1)
                take = use & (peak >= cutoff)
                ok = take & (truth[q, 1, p[:, 1].argmax(1)] == 1)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        projected=(use & opportunity).sum(),
                        shared=(use & ((now[:, :, 0] * now[:, :, 2]).sum(1) > 0)).sum(),
                        events=obs[use, 1].sum(),
                        expected=p[use, 1].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=peak[take].sum(),
                        half=(ok & (lag >= 96)).sum(),
                    )
                )
        comparisons = tests
        if attribution is not None:
            comparisons = tests + attribution(scores)
        compare(
            rows,
            d,
            r,
            use,
            64,
            "next",
            split,
            scores,
            comparisons,
            ["joint", "role", "trade", "equal", "trader", "ally_target"],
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
            tests + extra,
            ["winner"],
        )
        print(split, calls[-3], flush=True)
    for suffix, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"{prefix}_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(study)
