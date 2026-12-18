"""Conditional responder ranking using only pre-cut features after selecting actual trades.

Use the victim's surviving teammates immediately after the first death.
Allow intervening deaths. Score ties fractionally and evaluate path exposure
over 16 alternatives per half-second horizon through 1.5 seconds.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:n, -1, :, 5] > 0
    with np.load(OUT / "outcomes-local.npz") as data:
        when = data["when"][:n]
        who = data["who"][:n]
    ticks = np.where(when > 0, when, 999)
    assert not ((when > 0) & ~live).any()
    order = ticks.argsort(1)
    f, s, t = np.take_along_axis(ticks, order[:, :3], axis=1).T
    victim = order[:, 0]
    killer = who[np.arange(n), victim]
    keep = (f <= 64) & (f < s) & (killer >= 0) & (killer // 5 != victim // 5) & live[np.arange(n), killer.clip(min=0)]
    r = np.flatnonzero(keep)
    a, b = killer[r], victim[r]
    ids = np.arange(10)
    ally = live[r] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])

    eligible = ally.sum(1) >= 2
    actor = who[r, a]
    lag = ticks[r, a] - f[r]
    credited = (
        eligible
        & (lag > 0)
        & (lag <= 128)
        & (actor >= 0)
        & ally[np.arange(len(r)), actor.clip(min=0)]
        & (ticks[r, actor.clip(min=0)] >= ticks[r, a])
    )
    view = ally & np.load(OUT / "pastview-local.npz")["possible"][r, -1, :, a]
    edge = 5 * ids + a[:, None] % 5
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[r[:, None], edge]
    torso = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1, :, a, 0]
    np.testing.assert_array_equal(grid[..., 0, 0, 0, 0][ally], torso[ally])
    forward, mirror = grid.sum((3, 4, 5)).transpose(2, 0, 1)
    angle = degrees(h[:n, -1])[r, :, a]
    distance = np.linalg.norm(h[r, -1, :, :3] - h[r, -1, a, None, :3], axis=2)
    # The distance tie break is smaller than one path count.
    proximity = 1 / (distance + 1)
    scores = dict(
        uniform=np.zeros_like(angle),
        visible=view.astype(float),
        torso=torso.astype(float),
        angle=-angle,
        nearest=-distance,
        forward=forward,
        mirror=mirror,
        visible_nearest=view + proximity,
        forward_nearest=forward + proximity,
        mirror_nearest=mirror + proximity,
    )
    rows = []
    for scope, mask in (
        ("choice", eligible),
        ("hidden", eligible & ~view.any(1)),
        ("blocked", eligible & ~(torso & ally).any(1)),
    ):
        idx = np.flatnonzero(mask & credited)
        assert len(idx)
        j = actor[idx]
        choices = ally[idx]
        for key, z in scores.items():
            value = z[idx, j, None]
            higher = ((z[idx] > value) & choices).sum(1)
            tied = ((z[idx] == value) & choices).sum(1)
            assert (tied >= 1).all()
            top = (higher == 0) / tied
            rows.append(
                dict(
                    scope=scope,
                    recipe=key,
                    eligible=mask.sum(),
                    trades=len(idx),
                    series=dev.series.iloc[r[idx]].nunique(),
                    top_credit=top.sum(),
                    accuracy=top.mean(),
                    mean_rank=(higher + (tied + 1) / 2).mean(),
                    no_difference=((higher == 0) & (tied == choices.sum(1))).sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    table.to_csv(OUT / "traderank.csv", index=False)


if __name__ == "__main__":
    main()
