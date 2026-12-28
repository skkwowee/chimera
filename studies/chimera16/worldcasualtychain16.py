"""Redistribute fixed multiple-casualty mass among ordered two-kill patterns. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldcasualtypair16 import OUT, aux, compare, fit, folds, load_forecasts, main


def study(
    t,
    ix,
    log,
    d,
    r,
    q,
    k,
    v,
    role,
    win,
    victim,
    pooled,
    context,
    a,
    b,
    bank,
    *,
    extension=None,
    prefix="worldcasualtychain16",
):
    n = len(q)
    a, b = a.reshape(n, 40), b.reshape(n, 40)
    many = (t["dying"][ix][q[:, None], v] <= 160).astype(float)
    multi = many.sum(1) >= 2
    second = np.sort(t["dying"][ix][q[:, None], v], axis=1)[:, 1]
    targets = np.zeros((n, 2, 40))
    reason = np.zeros(n, int)
    for j, key in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, src, dst, gun, kind, _ = log[lo:hi].T
        age = stamp - t["tick"][ix[j]]
        ids = np.flatnonzero((age > 32) & (age <= 160) & (kind == 1))
        assert (len(ids) >= 2) == multi[j]
        if not multi[j]:
            continue
        assert age[ids[1]] == second[j]
        if age[ids[0]] == age[ids[1]] or (len(ids) > 2 and age[ids[1]] == age[ids[2]]):
            reason[j] = 1
            continue
        p, h = ids[:2]
        match = (a[j, None] == src[[p, h], None]) & (b[j, None] == dst[[p, h], None])
        if not (match.sum(1) == 1).all() or src[h] == dst[p] or dst[h] == dst[p] or not gun[[p, h]].all():
            reason[j] = 2
            continue
        targets[j] = match
    valid = multi & (reason == 0)
    i = a[:, :, None]
    j = b[:, :, None]
    c = a[:, None, :]
    h = b[:, None, :]
    legal = (c != j) & (h != j)
    cat = np.select([i == c, i == h, i // 5 == c // 5], [0, 1, 2], default=3)
    names = ["repeat", "trade", "same_side", "other_side", "unresolved"]

    def summarize(w):
        return np.stack([(w * (cat == s)).sum((1, 2)) for s in range(4)], 1)

    actual = targets[:, 0, :, None] * targets[:, 1, None, :]
    assert not actual[~legal].any()
    truth = np.c_[summarize(actual), reason > 0]
    np.testing.assert_array_equal(truth.sum(1), multi)
    # Permute the first shooter within live teammates for each possible first victim.
    swap = np.empty_like(a)
    for slot in range(10):
        m = b == slot
        for count in (4, 5):
            keep = m & (m.sum(1) == count)[:, None]
            swap[keep] = np.roll(np.where(keep)[1].reshape(-1, count), 1, axis=1).ravel()
    assert (a[q[:, None], swap] != a).all() and (b[q[:, None], swap] == b).all()
    rows, calls = [], []
    edge = np.repeat(q, 40)
    u = np.repeat(q, 9)
    z = bank["all"]
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        fold = test.argmax(0)

        def model(x, label, idx=q, mask=True, train=train, fold=fold):
            return np.vstack(
                [
                    fit(x, label, idx, (train[l : l + 3] & mask).astype(float), True, pen=30)
                    for l in range(0, len(train), 3)
                ]
            )[fold]

        x = pooled["all"].reshape(len(u), -1)
        coef = np.vstack(
            [
                fit(x, many.ravel(), np.arange(len(u)), train[l : l + 3, u].astype(float), True, pen=30)
                for l in range(0, len(train), 3)
            ]
        )
        p = expit((x * coef[fold[u]]).sum(1)).reshape(-1, 9)
        zero = (1 - p).prod(1)
        mass = 1 - zero - zero * (p / (1 - p)).sum(1)
        freq = (train @ truth) / ((train @ multi.astype(float))[:, None])
        unresolved = freq[fold, -1:]

        def rates(label, train=train, fold=fold):
            idx = np.repeat(np.arange(valid.sum()), 40)
            co = np.vstack(
                [
                    fit(z[valid[edge]], label[valid].ravel(), idx, train[l : l + 3, valid].astype(float), False, pen=30)
                    for l in range(0, len(train), 3)
                ]
            )[fold]
            return np.exp((z * co[edge]).sum(1)).reshape(-1, 40)

        one = rates(targets[:, 0])
        two = rates(targets[:, 1])
        shared = rates(targets.mean(1))

        def joint(first, second_rate):
            first = first / first.sum(1, keepdims=True)
            w = legal * second_rate[:, None, :]
            return first[:, :, None] * w / w.sum(2, keepdims=True)

        def pattern(w, unresolved=unresolved):
            return np.c_[summarize(w) * (1 - unresolved), unresolved]

        raw = joint(one, two)
        options = dict(
            order=pattern(raw),
            swap=pattern(joint(one[q[:, None], swap], two)),
            same=pattern(joint(one, one)),
            rotated=pattern(joint(one[q[:, None], swap], one)),
            shared=pattern(joint(shared, shared)),
            shuffled=pattern(joint(shared[q[:, None], swap], shared)),
            base=freq[fold],
        )
        if extension is not None:
            options, extra_tests, extra_values = extension(
                d,
                r,
                q,
                train,
                fold,
                valid,
                targets,
                truth,
                legal,
                cat,
                one,
                z,
                swap,
                options,
                a,
                b,
                t["now"][ix, :, :3],
            )
        scores = {}
        target = 0.998 * win + 0.001

        def loss(p):
            return ((p - win) ** 2)[:, None]

        co = model(np.c_[context, truth], target)
        base = (context * co[:, :-5]).sum(1)
        shift = expit(base[:, None] + co[:, -5:]) - expit(base)[:, None]
        winners = dict(direct=loss(expit((context * model(context, target)).sum(1))))
        for name, cond in options.items():
            np.testing.assert_allclose(cond.sum(1), 1)
            pred = cond * mass[:, None]
            err = (pred - truth) ** 2
            scores[name] = np.c_[err.sum(1) + (mass - multi) ** 2, err, ((cond - truth) ** 2).sum(1) * multi]
            winners[name] = loss(expit(base) + (shift * pred).sum(1))
            for s, label in enumerate(names[:4]):
                for cutoff in [0.1, 0.25, 0.5]:
                    take = use & (pred[:, s] >= cutoff)
                    ok = take & (truth[:, s] == 1)
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            role=label,
                            threshold=cutoff,
                            reads=use.sum(),
                            events=truth[use, s].sum(),
                            multiple=(multi & use).sum(),
                            mass=mass[use].sum(),
                            ties=((reason == 1) & use).sum(),
                            other=((reason == 2) & use).sum(),
                            expected=pred[use, s].sum(),
                            calls=take.sum(),
                            correct=ok.sum(),
                            false=(take & ~ok).sum(),
                            forecast=pred[take, s].sum(),
                            one=(ok & (second >= 96)).sum(),
                        )
                    )
        tests = [("order", m) for m in options if m != "order"]
        tests.extend(
            [("same", "base"), ("same", "rotated"), ("shared", "base"), ("shared", "shuffled"), ("shared", "same")]
        )
        if extension is not None:
            tests = extra_tests
        compare(rows, d, r, use, 32, "sequence", split, scores, tests, ["joint", *names, "conditional_mass"])
        for name, p in zip(
            ["neural", "aux", "sham"], aux(context, win, truth[:, 1], train, fold, use)[:, :, 0].T, strict=True
        ):
            winners[name] = loss(p)
        compare(
            rows,
            d,
            r,
            use,
            32,
            "value",
            split,
            winners,
            [
                *(extra_values if extension is not None else []),
                ("shared", "direct"),
                ("same", "direct"),
                ("order", "direct"),
                ("order", "base"),
                ("aux", "neural"),
                ("aux", "sham"),
                ("aux", "direct"),
            ],
            ["winner"],
        )
        print(split, truth[use].sum(0), flush=True)
    for key, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"{prefix}_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(study, edges=True)
