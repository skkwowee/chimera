"""Test defender movement relative to utility loss and C4 ownership in preplant history."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from reliability16 import score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# isort: split
from firstweight15 import interval
from swing15 import weights


def norm(x):
    return np.linalg.norm(x, axis=-1)


def design(d, h, inv):
    # Latest eligible single-player loss. A drop need not be a throw.
    c = inv[:, :, :5, 0]
    u = inv[:, :, :5, 1:6]
    hp = h[..., 5]
    loss = (u[:, 1:] < u[:, :-1]).any(-1) & (hp[:, 1:, :5] > 0)
    stable = c[:, :-4] * c[:, 1:-3] * c[:, 2:-2] * c[:, 3:-1] * c[:, 4:]
    valid = (stable.sum(-1) == 1) & (loss[:, 1:-2].sum(-1) == 1) & ~(stable * loss[:, 1:-2]).any(-1)
    valid &= (hp[:, 4:, :5] > 0).sum(-1) >= 3
    valid &= (hp[:, 4:, 5:] > 0).any(-1)
    ix = np.flatnonzero(valid.any(1) & (h[:, -1, 0, 13] == 0))
    t = 14 - valid[ix, ::-1].argmax(1)
    carrier = c[ix, t].argmax(1)
    src = loss[ix, t - 1].argmax(1)
    xyz = h[ix, t, :, :3]
    start = h[ix, t - 2, :, :3]
    end = h[ix, t + 2, :, :3]
    a = np.arange(len(ix))
    origin = xyz[a, src]
    distance = norm(xyz[:, :5] - origin[:, None])
    speed = norm(xyz[:, :5] - start[:, :5])
    cost = abs(distance - distance[a, carrier, None]) / 600 + abs(speed - speed[a, carrier, None]) / 200
    cost[hp[ix, t + 2, :5] <= 0] = np.inf
    cost[a, src] = cost[a, carrier] = np.inf
    assert np.isfinite(cost.min(1)).all()
    peer = cost.argmin(1)
    ct = xyz[:, 5:]
    keep = hp[ix, t + 2, 5:] > 0
    pre = ct - start[:, 5:]
    post = end[:, 5:] - ct

    def pool(x):
        return np.column_stack(
            [(x * keep).sum(1) / keep.sum(1), np.where(keep, x, -np.inf).max(1), np.where(keep, x, np.inf).min(1)]
        )

    def direction(point):
        v = point[:, None] - ct
        return v / norm(v)[..., None].clip(min=1)

    def motion(slot, earlier=False):
        axis = direction(origin) - direction(xyz[a, slot])
        # Earlier placebo uses the preceding half-second steps, scaled to one second.
        first = 2 * (h[ix, t - 1, 5:, :3] - start[:, 5:])
        second = 2 * pre - first
        vectors = (second, second - first) if earlier else (post, post - pre)
        return np.column_stack([pool((axis * v).sum(2)) for v in vectors])

    def geometry(slot):
        return np.column_stack(
            [
                distance[a, slot],
                speed[a, slot],
                pool(norm(ct - xyz[a, slot, None])),
                pool(((direction(origin) - direction(xyz[a, slot])) * pre).sum(2)),
            ]
        )

    now = hp[ix, -1].reshape(-1, 2, 5)
    context = np.column_stack(
        [
            d.seconds.to_numpy()[ix],
            t,
            (now > 0).sum(2),
            now.sum(2),
            h[ix, -1, :, 7].reshape(-1, 2, 5).sum(2),
            (hp[ix, t - 2] - hp[ix, t + 2]).reshape(-1, 2, 5).sum(2),
            pool(norm(ct - origin[:, None])),
            pool(norm(post)),
            pool(norm(pre)),
            geometry(carrier),
            geometry(peer),
            norm(h[ix, -1, carrier, :3] - h[ix, -3, carrier, :3]),
            hp[ix, -1, carrier],
        ]
    )
    return ix, dict(
        context=context,
        carrier=np.column_stack([context, motion(carrier)]),
        peer=np.column_stack([context, motion(peer)]),
        earlier=np.column_stack([context, motion(carrier, earlier=True)]),
    )


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    ix, features = design(d, h, inv)
    plant = np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1)
    eligible = ix[ix < len(dev)]
    frame = dev.iloc[eligible]
    np.testing.assert_array_equal(dev.win, d.win[: len(dev)])
    w = weights(frame)
    lookup = np.full(len(d), -1)
    lookup[ix] = np.arange(len(ix))
    rows = []
    for split in ("teams", "maps"):
        parts = list(folds(d, split == "maps"))
        for target, label in [("plant5", plant), ("win", d.win.to_numpy())]:
            y = label[eligible].astype(float)
            pred = {key: np.full(len(y), np.nan) for key in features}
            for _, _, train, test in parts:
                tr = train[lookup[train] >= 0]
                te = test[lookup[test] >= 0]
                if not len(te):
                    continue
                train_w = weights(d.iloc[tr]) * len(tr)
                for key, x in features.items():
                    scaler = StandardScaler().fit(x[lookup[tr]])
                    model = LogisticRegression(C=0.01, max_iter=300)
                    model.fit(scaler.transform(x[lookup[tr]]), label[tr], sample_weight=train_w)
                    pred[key][lookup[te]] = model.predict_proba(scaler.transform(x[lookup[te]]))[:, 1]
            if target == "win":
                pred["incumbent"] = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"][eligible]
            for key, p in pred.items():
                assert np.isfinite(p).all()
                delta = (p - y) ** 2 - (pred["carrier"] - y) ** 2
                pair = (
                    interval(frame, w, delta)
                    if frame.series.nunique() == 16
                    else dict(gain=w @ delta, lower=np.nan, upper=np.nan)
                )
                rows.append(
                    dict(split=split, target=target, model=key, n=len(y), events=int(y.sum()), **score(p, y, w), **pair)
                )
    out = pd.DataFrame(rows)
    print(out[["split", "target", "model", "n", "events", "brier", "gain", "lower", "upper"]].to_string(index=False))
    out.to_csv(OUT / "distraction.csv", index=False)


if __name__ == "__main__":
    main()
