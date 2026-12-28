"""Shared opportunities immediately before fresh preplant injuries. Development only."""

import numpy as np
import pandas as pd
from crocoiteonsetrays16 import cast, sample
from scipy.special import expit
from worldbroad16 import OUT, compare, development, fit, folds, load_forecasts


def responses(z):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    wait = np.zeros(len(z["r"]))
    for h, (r, t, i, j) in enumerate(zip(z["r"], z["t"], z["i"], z["j"], strict=True)):
        lo, hi = np.searchsorted(e[:, 0], [r, r + 1])
        _, stamp, a, b, gun, kind, hp = e[lo:hi].T
        valid = (
            (gun == 1)
            & (kind == 0)
            & (hp > 0)
            & (b == i)
            & (a >= 0)
            & (a // 5 == j // 5)
            & (a != j)
            & (stamp > t)
            & (stamp <= t + 64)
        )
        if valid.any():
            wait[h] = (stamp[valid].min() - t) / 64
    return wait


def panel(ray_cache=None):
    z = sample()
    d = development()[0]
    r, i, j = z["r"], z["i"], z["j"]
    q = np.arange(len(r))
    slot = np.arange(10)
    enemy = slot[:, None] // 5 != slot // 5

    def at(h):
        return z["x"][:, np.searchsorted(z["off"], h)]

    def geometry(h):
        x = at(h)
        rays = cast(d, z, h)
        if ray_cache is not None:
            ray_cache[h] = rays
        clear = rays[:, :, :, 0] & enemy & (x[:, :, 14, None] < 0.1)
        gap = x[:, None, :, :3] - x[:, :, None, :3]
        gap[:, :, :, 2] -= 19
        yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
        view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        angle = np.arccos(((view[:, :, None] * gap).sum(3) / np.linalg.norm(gap, axis=3).clip(1)).clip(-1, 1))
        return clear, clear * np.exp(-np.rad2deg(angle) / 15)

    line, aim = geometry(-1)
    old, earlier = geometry(-16)
    x = at(-1)
    live = x[:, :, 5] > 0
    assert live[q, i].all() and live[q, j].all()
    after = at(0)
    side = np.where(slot < 5, 1, -1)

    def net(a):
        return (a * side).sum(1)

    def support(c, f, src, dst):
        mask = (slot // 5 == src[:, None] // 5) & (slot != src[:, None])
        return np.c_[(c[q, :, dst] * mask).sum(1), (f[q, :, dst] * mask).sum(1)]

    def both(c, f):
        return np.c_[support(c, f, j, i), support(c, f, i, j)]

    def diffuse(a):
        possible = live[:, None, :] & enemy
        val = possible * a.sum(2, keepdims=True) / possible.sum(2, keepdims=True).clip(1)
        np.testing.assert_allclose(val.sum(2), a.sum(2), atol=1e-6)
        return val

    actual = both(line, aim)
    expected = both(diffuse(line), diffuse(aim))
    stale = both(old, earlier)
    gap = np.linalg.norm(x[q, i, :3] - x[q, j, :3], axis=1)
    basic = np.c_[
        np.ones(len(r)),
        side[i],
        (z["t"] - z["start"]) / 6400,
        z["dmg"] / 100,
        gap / 1000,
        live[:, :5].sum(1),
        live[:, 5:].sum(1),
        net(live * x[:, :, 5]) / 100,
        net(live * x[:, :, 6]) / 100,
        net(live * x[:, :, 7]) / 4500,
        x[q, i, 5] / 100,
        x[q, j, 5] / 100,
        after[q, i, 5] / 100,
        after[q, j, 5] / 100,
        after[q, i, 5] == 0,
        after[q, j, 5] == 0,
        line[q, i, j],
        line[q, j, i],
        aim[q, i, j],
        aim[q, j, i],
    ]

    def augment(a):
        return np.c_[basic, a, a * side[i, None]]

    bank = dict(
        basic=basic,
        spread=augment(expected),
        current=augment(actual),
        stale=augment(stale),
        joint=augment(np.c_[expected, actual - expected]),
    )
    return z, d, bank, x, after, line, aim, old, earlier, actual


def main():
    z, d, bank, _, _, line, _, _, _, actual = panel()
    r = z["r"]
    q = np.arange(len(r))
    wait = responses(z)
    outputs = {"reply": (wait > 0).astype(float), "winner": d.win.to_numpy()[r]}
    rows = []
    calls = []
    n = len(load_forecasts()[0])
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, n, split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        for tr, te in zip(train, test, strict=True):
            assert not np.isin(r[te], r[tr]).any()
        w = train / np.bincount(r)[r]
        losses = {name: [] for name in bank}
        for endpoint, y in outputs.items():
            for name, features in bank.items():
                co = np.vstack(
                    [fit(features, 0.998 * y + 0.001, q, w[h : h + 5], True, pen=30) for h in range(0, len(w), 5)]
                )
                prob = expit((features * co[test.argmax(0)]).sum(1))
                losses[name].append((prob - y) ** 2)
                if endpoint == "reply":
                    for cutoff in [0.2, 0.4, 0.6]:
                        take = use & (prob >= cutoff)
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                threshold=cutoff,
                                reads=use.sum(),
                                events=y[use].sum(),
                                shared=(line[use].sum(1) >= 2).any(1).sum(),
                                multiple=(line[use].sum(2) >= 2).any(1).sum(),
                                defender=(actual[use, 0] > 0).sum(),
                                attacker=(actual[use, 2] > 0).sum(),
                                calls=take.sum(),
                                correct=y[take].sum(),
                                false=take.sum() - y[take].sum(),
                                expected=prob[take].sum(),
                                half=(wait[take] >= 0.5).sum(),
                            )
                        )
        compare(
            rows,
            d,
            r,
            use,
            0,
            "injury",
            split,
            {name: np.column_stack(val) for name, val in losses.items()},
            [
                ("spread", "basic"),
                ("current", "basic"),
                ("current", "spread"),
                ("current", "stale"),
                ("joint", "spread"),
                ("joint", "current"),
            ],
            list(outputs),
        )
        print(calls[-1], flush=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldinjuryangles16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
