"""Rank the credited responder in the victim's living teammate set.
The identities and order of losses condition this diagnostic. Equal scores
share top credit and receive their mean reciprocal rank over possible ties.
"""

from pathlib import Path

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
    keep = (f <= 192) & (f < s) & (killer >= 0) & (killer // 5 != victim // 5) & live[np.arange(n), killer.clip(min=0)]
    r = np.flatnonzero(keep)
    a, b = killer[r], victim[r]
    ids = np.arange(10)
    ally = live[r] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])
    eligible = ally.any(1)
    kind, clip, reload = np.load(OUT / "readystate-local.npy")[r, -1].transpose(2, 0, 1)
    ready = ally & (kind >= 4) & (clip > 0) & (reload == 0)
    view = ally & np.load(OUT / "pastview-local.npz")["possible"][r, -1, :, a]
    visible = view.any(1)
    delay = s[r] - f[r]
    direct = eligible & (order[r, 1] == a) & (s[r] < t[r]) & (delay <= 128)
    actor = who[r, a]
    credited = direct & (actor >= 0) & ally[np.arange(len(r)), actor.clip(min=0)]
    assert direct.sum() == 247 and (direct & visible).sum() == 17
    assert (ticks[r[credited], actor[credited]] > s[r[credited]]).all()
    angle = degrees(h[:n, -1])[r, :, a]
    distance = np.linalg.norm(h[r, -1, :, :3] - h[r, -1, a, None, :3], axis=2)
    scores = dict(
        uniform=np.zeros_like(angle),
        nearest=-distance,
        angle=-angle,
        visible=view.astype(float),
        view_angle=200 * view - angle,
        ready=ready.astype(float),
    )
    rows = []
    for scope, mask in (
        ("all", eligible),
        ("choice", ally.sum(1) >= 2),
        ("visible", visible),
        ("mixed", visible & (ally & ~view).any(1)),
    ):
        for limit in (32, 64, 128):
            idx = np.flatnonzero(mask & credited & (delay <= limit))
            assert len(idx)
            j = actor[idx]
            choices = ally[idx]
            for key, z in scores.items():
                actual = z[idx, j, None]
                higher = ((z[idx] > actual) & choices).sum(1)
                tied = ((z[idx] == actual) & choices).sum(1)
                assert (tied >= 1).all()
                top = (higher == 0) / tied
                rank = higher + (1 + tied) / 2
                rr = sum((tied >= k) / (higher + k) for k in range(1, 5)) / tied
                rows.append(
                    dict(
                        scope=scope,
                        seconds=limit / 64,
                        recipe=key,
                        windows=mask.sum(),
                        direct=(mask & direct & (delay <= limit)).sum(),
                        credited=len(idx),
                        series=dev.series.iloc[r[idx]].nunique(),
                        visible_actor=view[idx, j].sum(),
                        expected_visible=(view[idx].sum(1) / choices.sum(1)).sum(),
                        top=top.sum(),
                        top_rate=top.mean(),
                        mean_rank=rank.mean(),
                        mrr=rr.mean(),
                    )
                )
    table = pd.DataFrame(rows)
    print(
        table[(table.seconds == 2) & (table.recipe.isin(["visible", "angle", "nearest", "uniform", "view_angle"]))]
        .round(3)
        .to_string(index=False)
    )
    table.to_csv(Path(__file__).parent / "development" / "replyactor.csv", index=False)


if __name__ == "__main__":
    main()
