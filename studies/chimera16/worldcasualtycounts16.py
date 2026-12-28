"""Multiple casualties vs direct role pooling from +32. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldcasualtypair16 import OUT, aux, compare, fit, folds, load_forecasts, main


def study(t, ix, log, d, r, q, k, v, role, win, victim, pooled, context):
    death = np.full((len(q), 10), 161)
    for j, key in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, _, b, _, kind, _ = log[lo:hi].T
        age = stamp - t["tick"][ix[j]]
        take = (age > 32) & (age <= 160) & (kind == 1)
        assert ((b[take] >= 0) & (b[take] < 10)).all()
        np.minimum.at(death[j], b[take], age[take])
    np.testing.assert_array_equal(death, np.minimum(t["dying"][ix], 161))
    times = death[q[:, None], v]
    many = (times <= 160).astype(float)
    second = np.sort(times, axis=1)[:, 1]
    u = np.repeat(q, 9)
    masks = [role == i for i in range(3)]

    def counts(p):
        return np.stack([(p * m).sum(1) for m in masks], 1)

    def distribution(p):
        result = []
        for m in masks:
            dist = np.ones((len(q), 1))
            for prob in p[m].reshape(len(q), -1).T:
                dist = (
                    np.c_[dist * (1 - prob[:, None]), np.zeros(len(q))] + np.c_[np.zeros(len(q)), dist * prob[:, None]]
                )
            result.append(dist)
        joint = np.einsum("ij,ik,il->ijkl", *result).reshape(len(q), -1)
        np.testing.assert_allclose(joint.sum(1), 1)
        return joint

    grid = np.indices((2, 5, 5)).reshape(3, -1).T
    multi = grid.sum(1) >= 2
    obs = counts(many)
    event = obs.sum(1) >= 2

    def net(z):
        return z[:, 2] - z[:, 0] - z[:, 1]

    # Preserve prior context and add role summaries. Smaller signed alternative shares slopes across teams.
    z = pooled["all"][:, :, 7:]
    parts = [z[m].reshape(len(q), -1, z.shape[2]) for m in masks]
    own = np.concatenate(parts[:2], 1)
    signed = np.c_[context[:, :4], context[:, -4:], own.max(1) - parts[2].max(1), own.mean(1) - parts[2].mean(1)]
    roles = np.column_stack(
        [context[:, :4], context[:, -4:], parts[0][:, 0]]
        + [fn(x, axis=1) for x in parts[1:] for fn in [np.max, np.mean]]
    )
    rows, calls = [], []
    n = len(load_forecasts()[0])
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, n, split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        fold = test.argmax(0)

        def model(x, y, idx=q, train=train, fold=fold):
            return np.vstack(
                [fit(x, y, idx, train[l : l + 4].astype(float), True, pen=30) for l in range(0, len(train), 4)]
            )[fold]

        target = 0.998 * win + 0.001

        def binary(x, y):
            return expit((x * model(x, 0.998 * y + 0.001)).sum(1))

        design = pooled["all"].reshape(len(u), -1)
        beta = model(design, victim.ravel(), u)
        rate = np.exp((design * beta[u]).sum(1)).reshape(-1, 9)
        first = counts(rate / (1 + rate.sum(1, keepdims=True)))
        scores = {}
        probabilities = {}
        forecasts = {}
        for name in ("all", "static", "reverse", "peer"):
            x = pooled[name].reshape(len(u), -1)
            coef = np.vstack(
                [
                    fit(x, many.ravel(), np.arange(len(u)), train[l : l + 3, u].astype(float), True, pen=30)
                    for l in range(0, len(train), 3)
                ]
            )
            p = expit((x * coef[fold[u]]).sum(1)).reshape(-1, 9)
            joint = distribution(p)
            forecasts[name] = joint
            np.testing.assert_allclose(joint @ grid, counts(p), atol=1e-8)
            prob = joint[:, multi].sum(1)
            scores[name] = np.c_[
                ((p - many) ** 2).mean(1),
                (prob - event) ** 2,
                (net(counts(p)) - net(obs)) ** 2,
                (p.sum(1) - many.sum(1)) ** 2,
            ]
            probabilities[name] = prob
        probabilities.update(
            global_direct=binary(context, event), roles_direct=binary(roles, event), signed_direct=binary(signed, event)
        )
        for name, prob in probabilities.items():
            for cutoff in [0.25, 0.5, 0.75]:
                take = use & (prob >= cutoff)
                ok = take & event
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        events=(use & event).sum(),
                        expected=prob[use].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=prob[take].sum(),
                        half=(ok & (second >= 64)).sum(),
                        one=(ok & (second >= 96)).sum(),
                    )
                )
        compare(
            rows,
            d,
            r,
            use,
            32,
            "direct",
            split,
            {name: ((p - event) ** 2)[:, None] for name, p in probabilities.items()},
            [("all", n) for n in probabilities if n.endswith("_direct")],
            ["multiple"],
        )
        compare(
            rows,
            d,
            r,
            use,
            32,
            "casualties",
            split,
            scores,
            [("all", key) for key in scores if key != "all"],
            ["slot", "multiple", "net", "total"],
        )

        def loss(p):
            return ((p - win) ** 2)[:, None]

        winners = {}
        tests = []
        for key, x in [("global", context), ("signed", signed), ("roles", roles)]:
            winners[key] = loss(binary(x, win))
            co = model(np.c_[x, counts(victim)], target)
            raw = (x * co[:, :-3]).sum(1)
            winners[key + "_first"] = loss(
                expit(raw) + ((expit(raw[:, None] + co[:, -3:]) - expit(raw)[:, None]) * first).sum(1)
            )
            co = model(np.c_[x, obs], target)
            value = expit((x * co[:, :-3]).sum(1)[:, None] + co[:, -3:] @ grid.T)
            for name in ("all", "static"):
                winners[key + "_" + name] = loss((value * forecasts[name]).sum(1))
            tests.extend(
                [
                    (key + "_first", key),
                    (key + "_all", key),
                    (key + "_all", key + "_first"),
                    (key + "_all", key + "_static"),
                ]
            )
        for name, p in zip(
            ["neural", "aux", "sham"], aux(signed, win, event, train, fold, use)[:, :, 0].T, strict=True
        ):
            winners[name] = loss(p)
        tests.extend(
            [
                ("signed", "global"),
                ("roles", "global"),
                ("signed", "roles"),
                ("aux", "neural"),
                ("aux", "sham"),
                ("aux", "signed"),
            ]
        )
        tests.append(("global_all", "signed"))
        compare(rows, d, r, use, 32, "value", split, winners, tests, ["winner"])
        print(split, obs[use].sum(0), (use & event).sum(), flush=True)
    for key, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worldcasualtycounts16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(study)
