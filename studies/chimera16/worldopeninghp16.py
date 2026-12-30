"""Project per-player health and next casualty from opening state. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worlddirectionvalue16 import OUT, compare, degrees, fit, main
from worldopeningbranches16 import labels
from worldopentradeonset16 import rays


def outcomes(d, k, stop, trade, u, i, hp):
    target, other = labels(d, k, stop, trade, u, i)
    with np.load(OUT / "popfire-local.npz") as z:
        events = z["events"]
    loss = np.zeros_like(hp, dtype=float)
    casualty = np.zeros_like(loss)
    for h, (row, t, plant) in enumerate(zip(d.trigger_row, d.trigger_tick, d.trigger_plant, strict=True)):
        lo, hi = np.searchsorted(events[:, 0], [row, row + 1])
        _, tick, _, v, _, kind, damage = events[lo:hi].T
        use = (tick > t) & (tick <= t + 320) & (tick < plant) & (v >= 0) & (v < 10)
        hurt = use & (kind == 0) & (damage > 0)
        np.add.at(loss[h], v[hurt], damage[hurt])
        dead = use & (kind == 1)
        loss[h, v[dead]] = hp[h, v[dead]]
        casualty[h, v[dead & (tick == t + stop[h])]] = 1
    assert not casualty[hp <= 0].any()
    same = np.arange(10) // 5 == k[:, None] // 5
    a = (casualty * same).sum(1) > 0
    b = (casualty * ~same).sum(1) > 0
    assert (a[target < 10]).all() and (b[(target >= 10) & (target < 20)]).all()
    print(
        "other opener side, responder side, both, neither",
        *[int((other & mask).sum()) for mask in (a & ~b, b & ~a, a & b, ~(a | b))],
    )
    return casualty, np.minimum(loss, hp)


def experiment(d, k, stop, trade, u, i, full, direct, win, swap, record, rows, *, now, past, age, extension=None):
    n = len(d)
    hp = now[:, :, 5].clip(0, 100).astype(float)
    casualty, loss = outcomes(d, k, stop, trade, u, i, hp)
    g, s = np.where(hp > 0)
    assert len(g) == 9 * n
    a, b, c = np.where(
        (hp[:, :, None] > 0) & (hp[:, None, :] > 0) & (np.arange(10)[:, None] // 5 != np.arange(10)[None, :] // 5)
    )
    vis, fog = rays(d, now, age / 64)
    aim = np.exp(-degrees(now) / 16)
    speed = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2).clip(0, 70) / 70
    dist = np.linalg.norm(now[a, b, :3] - now[a, c, :3], axis=1)
    edge = np.c_[
        np.exp(-dist / 600),
        vis[a, b, c],
        fog[a, b, c],
        aim[a, b, c],
        aim[a, c, b],
        aim[a, c, b] * vis[a, c, b] * (~fog[a, c, b]),
        c == k[a],
    ]
    pool = np.zeros((n, 10, edge.shape[1]))
    np.maximum.at(pool, (a, b), edge)
    side = s // 5 == k[g] // 5
    x = np.c_[
        np.ones(len(g)), side, s == k[g], s < 5, hp[g, s] / 100, speed[g, s], now[g, s, 14].clip(0, 2), pool[g, s]
    ]
    idx = 2 * g + side.astype(int)

    def total(value):
        return np.bincount(idx, weights=value, minlength=2 * n).reshape(n, 2)

    if extension is not None:
        return extension(d, now, vis, fog, aim, g, s, x, casualty, total, direct, win, record, rows)
    compact = direct
    direct = np.c_[direct, np.column_stack([total(col) for col in x[:, 5:].T]) / 5]
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        old = (fit(compact, win, fold, series) - win) ** 2
        small = np.full(n, np.nan)
        base = (fit(direct, win, fold, series) - win) ** 2
        preds = {key: np.full(n, np.nan) for key in ("death", "hp", "both")}
        actual = [casualty[g, s], loss[g, s] / hp[g, s]]
        projected = [np.zeros((n, 2)), np.zeros((n, 2))]
        means = [np.zeros((n, 2)), np.zeros((n, 2))]
        for f in np.unique(fold):
            test = fold == f
            train = ~np.isin(series, series[test])
            masks = [(train[g], test[g])]
            for h in np.unique(ids[train] % 3):
                masks.append(((train & (ids % 3 != h))[g], (train & (ids % 3 == h))[g]))
            features = []
            for j, y in enumerate(actual):
                p = fit(x, y, fold[g], series[g], masks=masks)
                assert np.isfinite(p[(train | test)[g]]).all()
                scale = 1 if j == 0 else hp[g, s] / 100
                value = total(np.nan_to_num(p) * scale)
                features.append(value)
                projected[j][test] = value[test]
                means[j][test] = total(y * scale)[train].mean(0)
            small[test] = fit(np.c_[compact, features[0]], win, fold, series, masks=[(train, test)])[test]
            for name, z in zip(preds, [*features, np.column_stack(features)], strict=True):
                preds[name][test] = fit(np.c_[direct, z], win, fold, series, masks=[(train, test)])[test]
        record(split, 320, "vs_compact", "compact_death", (small - win) ** 2, old)
        record(split, 320, "vs_compact", "expanded_death", (preds["death"] - win) ** 2, old)
        for j, name in enumerate(("death", "hp")):
            truth = total(actual[j] * (1 if j == 0 else hp[g, s] / 100))
            record(
                split, 320, "side_mse", name, ((projected[j] - truth) ** 2).mean(1), ((means[j] - truth) ** 2).mean(1)
            )
        for name, p in preds.items():
            assert np.isfinite(p).all()
            record(split, 320, "win_brier", name, (p - win) ** 2, base)
        record(split, 320, "vs_death", "both", (preds["both"] - win) ** 2, (preds["death"] - win) ** 2)
    pd.DataFrame(rows).to_csv(OUT / "worldopeninghp16_scores.csv", index=False, float_format="%.10f")


def run(d, past, now, k, age, *args, extension=None):
    return compare(
        d, past, now, k, age, *args, extension=partial(experiment, now=now, past=past, age=age, extension=extension)
    )


if __name__ == "__main__":
    main(extension=run)
