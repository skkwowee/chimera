"""Does a second attacker add information beyond maximum threat? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldopeninghp16 import OUT, fit, main, run


def pressure(d, now, vis, fog, aim, g, s, x, casualty, total, direct, win, record, rows):
    n = len(d)
    live = now[:, :, 5] > 0
    enemy = live[g] & (np.arange(10) // 5 != s[:, None] // 5)
    clear = enemy & vis[g, :, s] & ~fog[g, :, s]
    incoming = aim[g, :, s]
    # Shift each candidate attacker's aim to a different live teammate.
    peer = np.tile(np.arange(10), (len(g), 1))
    for size in (4, 5):
        r = np.flatnonzero(enemy.sum(1) == size)
        slots = np.where(enemy[r])[1].reshape(-1, size)
        peer[r[:, None], slots] = np.roll(slots, 1, axis=1)
    shifted = np.take_along_axis(incoming, peer, axis=1)
    assert (peer[enemy] != np.where(enemy)[1]).all()
    np.testing.assert_allclose((shifted * enemy).max(1), (incoming * enemy).max(1))
    delta = now[g, :, :2] - now[g, s, None, :2]
    direction = delta / np.linalg.norm(delta, axis=2, keepdims=True).clip(min=1)

    def pair(score):
        order = np.argsort(-score, axis=1)
        a, b = order[:, 0], order[:, 1]
        idx = np.arange(len(g))
        two = score[idx, b]
        cosine = (direction[idx, a] * direction[idx, b]).sum(1).clip(-1, 1)
        return np.c_[score[idx, a], two, two * np.sqrt((1 - cosine) / 2)]

    real = pair(clear * incoming)
    wrong = pair(clear * shifted)
    np.testing.assert_allclose(real[:, 0], x[:, -2])
    count = clear.sum(1)
    base = np.c_[x, count / 5]
    rotated = base.copy()
    rotated[:, -3] = wrong[:, 0]
    unrestricted = pair(enemy * incoming)
    wrong_angle = pair(enemy * shifted)
    np.testing.assert_allclose(unrestricted[:, :2], wrong_angle[:, :2])
    models = dict(
        original=x,
        all_second=np.c_[base, unrestricted[:, 1]],
        all_angle=np.c_[base, unrestricted[:, 1:]],
        all_swap=np.c_[base, wrong_angle[:, 1:]],
        maximum=base,
        second=np.c_[base, real[:, 1]],
        angle=np.c_[base, real[:, 1:]],
        swap=np.c_[rotated, wrong[:, 1:]],
    )
    y = casualty[g, s]
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        baseline = (fit(direct, win, fold, series) - win) ** 2
        results = {}
        for name, z in models.items():
            risk = np.full(len(g), np.nan)
            pred = np.full(n, np.nan)
            for f in np.unique(fold):
                test = fold == f
                train = ~np.isin(series, series[test])
                masks = [(train[g], test[g])]
                for h in np.unique(ids[train] % 3):
                    masks.append(((train & (ids % 3 != h))[g], (train & (ids % 3 == h))[g]))
                p = fit(z, y, fold[g], series[g], masks=masks)
                assert np.isfinite(p[(train | test)[g]]).all()
                risk[test[g]] = p[test[g]]
                values = total(np.nan_to_num(p))
                pred[test] = fit(np.c_[direct, values], win, fold, series, masks=[(train, test)])[test]
            assert np.isfinite(pred).all() and np.isfinite(risk).all()
            results[name] = (((risk - y) ** 2).reshape(n, 9).mean(1), (pred - win) ** 2)
        for name, (player, winner) in results.items():
            record(split, 320, "casualty_brier", name, player, results["maximum"][0])
            record(split, 320, "winner_brier", name, winner, baseline)
        record(split, 320, "vs_swap", "angle", results["angle"][0], results["swap"][0])
    table = pd.DataFrame(rows)
    table["players"] = len(g)
    table["all_second_above_tenth"] = (unrestricted[:, 1] >= 0.1).sum()
    table["multiple_clear"] = (count >= 2).sum()
    table["second_above_tenth"] = (real[:, 1] >= 0.1).sum()
    table["max_changed"] = (abs(real[:, 0] - wrong[:, 0]) > 1e-6).sum()
    table.to_csv(OUT / "worldopeningpressure16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(run, extension=pressure))
