"""Forecast a helper hitting the spotter within a second of observing a teammate exposed."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from reliability16 import score
from sklearn.linear_model import LogisticRegression
from social16 import peer_index
from spothelp16 import orientation


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    links = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -1]
    row, src, dst = np.where(links)
    ids = np.arange(10)
    live = h[row, -1, :, 5] > 0
    eligible = live & (ids // 5 == dst[:, None] // 5) & (ids != dst[:, None])
    i, a = np.where(eligible & (eligible.sum(1) >= 2)[:, None])
    b = peer_index(eligible)[i, a]
    assert (a != b).all() and eligible[i, b].all()
    now = orientation(h, row, src, -1, distance=False)
    prev = orientation(h, row, src, -2, distance=False)
    r = row[i]
    j = src[i]
    near = np.exp(-np.linalg.norm(h[r, -1, a, :3] - h[r, -1, j, :3], axis=1) / 1000)
    base = np.column_stack(
        [near, links[r, a, j], links[r, j, a], h[r, -1, a, 5] / 100, h[r, -1, a, 7] / 5000, eligible[i].sum(1)]
    )
    target = dst[i]
    origin = h[r, -1, j, :3]
    offset = h[r, -1, target, :3] - origin
    focal_range = np.linalg.norm(offset, axis=1)
    assert (focal_range > 0).all()

    reverse = orientation(h, r, a, -1, distance=False)[np.arange(len(r)), j]
    earlier = orientation(h, r, a, -2, distance=False)[np.arange(len(r)), j]
    attention = orientation(h, r, target, -1, distance=False)[np.arange(len(r)), j]
    helper = now[i, a]
    controls = np.column_stack(
        [
            base,
            helper,
            prev[i, a],
            reverse,
            earlier,
            attention,
            np.exp(-focal_range / 1000),
            h[r, -1, j, 5] / 100,
            h[r, -1, j, 7] / 5000,
            helper * reverse,
        ]
    )

    def direction(t):
        yaw, pitch = np.deg2rad(h[r, t, j, 3:5]).T
        return np.column_stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])

    def bearing(slot):
        delta = h[r, -1, slot, :3] - origin
        return delta / np.linalg.norm(delta, axis=1, keepdims=True)

    def angle(view, unit):
        return np.arccos((view * unit).sum(1).clip(-1, 1)) / (np.pi / 2)

    exposed = bearing(target)
    support = bearing(a)
    current = direction(-1)
    old = direction(-2)
    # Current bearings are fixed when comparing the spotter view across time.
    toward = angle(old, exposed) - angle(current, exposed)
    away = angle(current, support) - angle(old, support)
    both = np.minimum(toward, away).clip(min=0)
    context = np.column_stack([controls, angle(current, support), angle(current, exposed), angle(exposed, support)])
    turn = np.column_stack([context, toward, away, both, both * helper])

    def motion(slot):
        delta = h[r, -2, slot, :3] - h[r, -3, slot, :3]
        return (np.linalg.norm(delta, axis=1) / 125).clip(max=1)

    def extend(speed):
        return np.column_stack([turn, speed, speed * toward, speed * both, speed * both * helper])

    assert ((target != b) & (target != a)).all()
    recipes = dict(context=context, turn=turn, sequence=extend(motion(target)), rotated=extend(motion(b)))
    assert all(np.isfinite(x).all() for x in recipes.values())
    damage = np.load(OUT / "outcomes-local.npz")["damage"]
    delay = damage[r, a, j]
    keep = r < len(dev)
    series = dev.series.to_numpy()[r[keep]]
    records = []
    for seconds in (1,):
        y = (delay > 0) & (delay <= 64 * seconds)
        for split in ("teams", "maps"):
            predictions = {k: np.full(len(r), np.nan) for k in recipes}
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                test = np.isin(r, te)
                if not test.any():
                    continue
                assert not (train & test).any()
                for key, x in recipes.items():
                    model = LogisticRegression(C=1, max_iter=300).fit(x[train], y[train])
                    predictions[key][test] = model.predict_proba(x[test])[:, 1]
            for key, p in predictions.items():
                assert np.isfinite(p[keep]).all()
                loss = (p[keep] - y[keep]) ** 2
                gain = (predictions["context"][keep] - y[keep]) ** 2 - loss
                by = pd.Series(gain).groupby(series).mean()
                records.append(
                    dict(
                        seconds=seconds,
                        split=split,
                        recipe=key,
                        pairs=keep.sum(),
                        hits=y[keep].sum(),
                        series=len(by),
                        better=(by > 0).sum(),
                        **score(p[keep], y[keep].astype(float), np.ones(keep.sum()) / keep.sum()),
                    )
                )
    t = pd.DataFrame(records)
    print(
        t[["split", "seconds", "recipe", "pairs", "hits", "series", "better", "brier", "auc", "ece"]].to_string(
            index=False
        )
    )
    t.to_csv(OUT / "divert.csv", index=False)


if __name__ == "__main__":
    main()
