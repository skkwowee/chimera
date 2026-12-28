"""Competing first casualties on all live opposing pairs at +32. Development only."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from worldplantwindow16 import aux
from worldregroup16 import compare, fit, folds


def main(extension=None, *, edges=False):
    with np.load(OUT / "exactfield-local.npz") as z:
        t = dict(z)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    d = development()[0]
    ix = np.flatnonzero((t["age"] == 32) & ~t["now"][:, :, 13].any(1))
    r, k, x = [t[key][ix] for key in ["r", "k", "now"]]
    q = np.arange(len(ix))
    win = (d.win.to_numpy()[r] == (k < 5)).astype(float)
    live = x[:, :, 5] > 0
    v = np.where(live)[1].reshape(-1, 9)
    grid = np.full(t["wall"].shape, -1)
    grid[t["e"], t["i"], t["j"]] = np.arange(len(t["e"]))
    u, a, b = np.where(grid[ix] >= 0)
    assert (np.bincount(u) == 40).all()
    e = grid[ix[u], a, b]
    assert (live[u, a] & live[u, b] & (a // 5 != b // 5)).all()
    death = np.full((len(q), 10), 65)
    truth = np.zeros((len(q), 10, 10))
    for j, key in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, i, h, _, kind, _ = log[lo:hi].T
        age = stamp - t["tick"][ix[j]]
        hit = (age > 32) & (age <= 64) & (kind == 1)
        assert ((h[hit] >= 0) & (h[hit] < 10)).all()
        np.minimum.at(death[j], h[hit], age[hit])
        sel = hit & (age == death[j].min())
        if sel.sum() == 1 and 0 <= i[sel].item() < 10:
            truth[j, i[sel].item(), h[sel].item()] = 1
    np.testing.assert_array_equal(death, np.minimum(t["dying"][ix], 65))
    first = death.min(1)
    targets = (death[q[:, None], v] == first[:, None]) & (first[:, None] <= 64)
    victim = targets / targets.sum(1, keepdims=True).clip(1)
    pair = truth[u, a, b].reshape(-1, 40)
    assert (victim.sum(1) == (first <= 64)).all()
    role = np.where(v == k[:, None], 0, np.where(v // 5 == k[:, None] // 5, 1, 2))

    def groups(p):
        return np.stack([(p * (role == i)).sum(1) for i in range(3)], 1)

    obs = groups(victim)
    involved = (a == k[u]) | (b == k[u])
    near = np.exp(-np.linalg.norm(x[u, a, :3] - x[u, b, :3], axis=1) / 600)
    angle = np.exp(-t["angle"][ix] / 16)
    clear = t["wall"][ix] & ~t["smoke"][ix] & (x[:, :, 14, None] < 0.1)
    cue = np.log1p(t["cues"][ix].sum(1))
    base = np.c_[np.ones(len(q)), k < 5, t["clock"][ix] / 100, x[q, k, 5] / 100]
    static = np.c_[
        base[u],
        a == k[u],
        b == k[u],
        b // 5 == k[u] // 5,
        x[u, a, 5] / 100,
        x[u, b, 5] / 100,
        x[u, a, 7] / 4500,
        x[u, b, 7] / 4500,
        near,
        clear[u, a, b],
        clear[u, b, a],
        angle[u, a, b],
        angle[u, a, b] * clear[u, a, b],
        angle[u, b, a] * clear[u, b, a],
        cue[u, a],
        cue[u, b],
    ]

    def move(mode):
        ray = t["options"][e, mode, :, 2].mean(1)
        return np.c_[ray, ray * angle[u, a, b]]

    motion = move(0)
    bank = dict(
        static=static,
        all=np.c_[static, motion],
        opener=np.c_[static, motion * involved[:, None]],
        other=np.c_[static, motion * ~involved[:, None]],
        reverse=np.c_[static, move(1)],
        peer=np.c_[static, move(2)],
    )

    def pool(z):
        out = np.zeros((len(q), 10, z.shape[1]))
        np.maximum.at(out, (u, b), z)
        return out[q[:, None], v]

    pooled = {key: pool(z) for key, z in bank.items()}
    context = np.c_[base, pooled["all"].max(1)[:, 4:]]
    own = np.where(np.arange(10) // 5 == k[:, None] // 5, 1, -1)
    resources = (x[:, :, [5, 6, 7]] * own[:, :, None] * live[:, :, None]).sum(1) / [100, 100, 4500]
    context = np.c_[context, resources, x[q, k, 7] / 4500]

    if extension is not None:
        return extension(
            t, ix, log, d, r, q, k, v, role, win, victim, pooled, context, *((a, b, bank) if edges else ())
        )

    def independent(p):
        mat = np.zeros_like(truth)
        mat[u, a, b] = p.ravel()
        total = mat.sum(2).reshape(-1, 2, 5).sum(2)
        denom = total[u, a // 5]
        value = (mat.sum(2)[u, a] * mat.sum(1)[u, b] / denom).reshape(-1, 40)
        alt = np.zeros_like(mat)
        alt[u, a, b] = value.ravel()
        for axis in (1, 2):
            np.testing.assert_allclose(alt.sum(axis), mat.sum(axis), atol=1e-8)
        return value

    rows, calls = [], []
    n = len(load_forecasts()[0])
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, n, split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        fold = test.argmax(0)

        def model(z, y, idx, train=train, fold=fold):
            return np.vstack(
                [fit(z, y, idx, train[l : l + 3].astype(float), True, pen=30) for l in range(0, len(train), 3)]
            )[fold]

        def predict(z, y):
            idx = np.repeat(q, y.shape[1])
            co = model(z, y.ravel(), idx)
            rate = np.exp((z * co[idx]).sum(1)).reshape(y.shape)
            return rate / (1 + rate.sum(1, keepdims=True))

        target = 0.998 * win + 0.001
        co = model(np.c_[context, obs], target, q)
        raw = (context * co[:, :-3]).sum(1)
        shift = expit(raw[:, None] + co[:, -3:]) - expit(raw)[:, None]

        def loss(p):
            return ((p - win) ** 2)[:, None]

        winners = dict(direct=loss(expit((context * model(context, target, q)).sum(1))))
        for scope, label in [("victim", victim), ("pair", pair)]:
            scores = {}
            models = {
                key: predict(z if scope == "pair" else pooled[key].reshape(label.size, -1), label)
                for key, z in bank.items()
            }
            if scope == "pair":
                models["independent"] = independent(models["all"])
            for name, p in models.items():
                err = p - label
                event = err.sum(1) ** 2
                parts = [(err**2).sum(1) + event, event]
                endpoints = ["joint", "death"]
                if scope == "victim":
                    g = groups(p)
                    parts.extend(((g - obs) ** 2).T)
                    endpoints += ["opener", "ally", "opponent"]
                    winners[name] = loss(expit(raw) + (shift * g).sum(1))
                else:
                    parts.extend(
                        [(err * involved.reshape(-1, 40)).sum(1) ** 2, (err * (~involved).reshape(-1, 40)).sum(1) ** 2]
                    )
                    endpoints += ["involved", "elsewhere"]
                scores[name] = np.column_stack(parts)
                best = p.argmax(1)
                for threshold in [0.25, 0.5, 0.75]:
                    take = use & (p.max(1) >= threshold)
                    ok = take & (label[q, best] == 1)
                    calls.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=name,
                            threshold=threshold,
                            reads=use.sum(),
                            events=label[use].sum(),
                            expected=p[use].sum(),
                            calls=take.sum(),
                            correct=ok.sum(),
                            false=(take & ~ok).sum(),
                            forecast=p[take].max(1).sum(),
                            quarter=(ok & (first >= 48)).sum(),
                            ranked=(use & (label[q, best] == 1)).sum(),
                        )
                    )
            compare(
                rows, d, r, use, 32, scope, split, scores, [("all", key) for key in scores if key != "all"], endpoints
            )
        for name, p in zip(
            ["neural", "aux", "sham"], aux(context, win, obs[:, 0], train, fold, use)[:, :, 0].T, strict=True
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
            [("all", "direct"), ("all", "static"), ("aux", "neural"), ("aux", "sham"), ("aux", "direct")],
            ["winner"],
        )
        print(split, obs[use].sum(0), pair[use].sum(), (pair * involved.reshape(-1, 40))[use].sum(), flush=True)
    for key, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worldcasualtypair16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
