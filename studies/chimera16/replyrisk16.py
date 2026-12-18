"""Predict the timing and identity of a second loss given each possible first pair."""

import numpy as np
import pandas as pd
from fallpair16 import labels
from firstrike16 import I, J, angles, design
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def inputs(d, h):
    valid, features = design(h)
    x = h[:, -1]
    live = x[..., 5] > 0
    cnt = live.reshape(-1, 2, 5).sum(2)
    other = cnt[:, I // 5] > 1
    ally = cnt[:, J // 5] > 1
    possible = np.stack([np.ones_like(valid), np.ones_like(valid), other, ally, np.ones_like(valid), other, ally], 2)
    state = context(d, h)[0]
    base = np.dstack([features["direct"], other, ally, np.broadcast_to(state[:, None], (len(d), 50, state.shape[1]))])
    peers = peer_index(live)
    rotate = peers[:, I] * 5 + J % 5
    np.testing.assert_array_equal(np.take_along_axis(valid, rotate, 1), valid)
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    kind, clip, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (clip > 0) & (reload == 0)
    dist, aim = angles(x)
    _, past = angles(h[:, -2])

    def support(z):
        # Maximum over live teammates of the candidate victim, excluding that victim.
        group = J[:, None] // 5 * 5 + (J[:, None] + np.arange(1, 5)) % 5
        return (z[:, group, I[:, None]] * live[:, group]).max(2)

    now = seen[:, -1]
    near = np.exp(-dist / 700)
    extra = np.dstack(
        [
            support(z)
            for z in (
                near,
                aim,
                aim * near,
                aim - past,
                now,
                seen[:, -3:].any(1),
                now * aim,
                now * ready[:, :, None],
                ready[:, :, None] * aim * near,
                now.transpose(0, 2, 1),
            )
        ]
    )
    return valid, possible, base, extra, rotate


def targets(valid):
    r, e = np.where(labels(valid))
    t = np.load(OUT / "outcomes-local.npz")["when"][r]
    t = np.where(t > 0, t, 999)
    first, second = t.argsort(1)[:, :2].T
    np.testing.assert_array_equal(first, J[e])
    a, b = np.sort(t, axis=1)[:, :2].T
    kind = np.select([second == I[e], second // 5 == I[e] // 5], [1, 2], default=3)
    return r, e, np.where(b == 999, 0, kind + 3 * ((b - a) > 32))


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    valid, possible, base, extra, rotate = inputs(d, h)
    r, e, label = targets(valid)
    assert possible[r, e, label].all()
    sel = r < n
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"fallcredit-{split}-local.npz")
        pred = data["pred"]
        delta = (data["joint"] - data["uniform"]).reshape(n, 50)
        values = np.load(OUT / f"order-{split}-local.npz")["values"]
        # T killer implies CT first loss. Collapse fast and later events for valuation.
        idx = np.where((I < 5)[:, None], [2, 5, 5, 6, 5, 5, 6], [1, 4, 4, 3, 4, 4, 3])
        v = values[:, idx]
        for mode in ("direct", "distance", "no_view", "support", "rotated"):
            x = base
            if mode != "direct":
                z = extra if mode == "support" else np.take_along_axis(extra, rotate[..., None], 1)
                if mode == "distance":
                    z = extra[..., :1]
                if mode == "no_view":
                    z = extra[..., [0, 1, 2, 3, 8]]
                x = np.dstack([base, z])
            q = np.full((n, 50, 7), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                model = LogisticRegression(C=0.25, max_iter=400).fit(x[r[train], e[train]], label[train])
                p = model.predict_proba(x[te].reshape(-1, x.shape[-1])).reshape(-1, 50, 7) * possible[te]
                q[te] = p / p.sum(2, keepdims=True)
            np.testing.assert_allclose(q.sum(2), 1)
            actual = q[r[sel], e[sel]]
            loss = -np.log(actual[np.arange(len(actual)), label[sel]])
            adjustment = (delta * (q * v).sum(2)).sum(1)
            if mode == "direct":
                control = adjustment
                reference = loss
            forecast = np.clip(pred + (adjustment - control), 0, 1)
            rows.append(
                dict(
                    split=split,
                    mode=mode,
                    events=len(loss),
                    conditional_nll=loss.mean(),
                    conditional_gain=(reference - loss).mean(),
                    conditional_series_better=int(
                        (pd.Series(reference - loss).groupby(dev.series.to_numpy()[r[sel]]).mean() > 0).sum()
                    ),
                    fast_direct_brier=np.mean((actual[:, 1] - (label[sel] == 1)) ** 2),
                    **score(forecast, y, w),
                    **interval(dev, w, (pred - y) ** 2 - (forecast - y) ** 2),
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "replyrisk.csv", index=False)


if __name__ == "__main__":
    main()
