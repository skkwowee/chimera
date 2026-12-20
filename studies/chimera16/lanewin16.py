"""Preplant spectator refits. Compare shot geometry, smoke and opponent movement.
Use 32..63 tick lags for movement to fit two quarter-seconds pre/post
within history. Choose nearest living opponent to pre-shot aim segment,
then rotate player assignment within surviving opponents for a control.
"""

import numpy as np
import pandas as pd
from formdefense16 import design_blocks
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression


def features(d, h):
    base, pre, _, _ = design_blocks(d, h)
    z = dict(np.load(OUT / "lane-local.npz"))
    r, j, lag, smoke, inside, start, aim, length = (
        z[k] for k in ["r", "j", "lag", "smoke", "inside", "start", "aim", "length"]
    )

    def pool(ix, values):
        v = np.zeros((len(d), 2, values.shape[1]))
        np.add.at(v, (r[ix], j[ix] // 5), values)
        return v.reshape(len(d), -1)

    fire = []
    clouds = []
    for age in range(3):
        sel = lag // 32 == age
        fire.append(pool(sel, np.c_[np.ones(sel.sum()), length[sel] / 2000, h[r[sel], -1, j[sel], 5] > 0]))
        clouds.append(pool(sel, np.c_[smoke[sel], inside[sel]]))
    k = (lag >= 32) & (lag < 64)
    idx = r[k]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[idx]
    p = 15 - lag[k] // 8
    row = np.arange(len(idx))
    delta = pose[row, p, :, :3] - start[k, None]
    delta[:, :, 2] += 45
    proj = (delta * aim[k, None]).sum(-1).clip(0, 2000)
    dist = np.linalg.norm(delta - proj[:, :, None] * aim[k, None], axis=-1)
    live = (pose[:, -1, :, 5] > 0) & (np.arange(10) // 5 != j[k, None] // 5)
    assert live.any(1).all()
    first = np.where(live, dist, np.inf).argmin(1)
    alt = np.where(live, (np.arange(10) - first[:, None] - 1) % 10, 99).argmin(1)

    def motion(player):
        step = delta[row, player, :2]
        unit = step / np.linalg.norm(step, axis=1, keepdims=True).clip(min=1)

        def move(t):
            v = (pose[row, t + 2, player, :2] - pose[row, t, player, :2]) / 64
            return np.c_[(unit * v).sum(1), np.linalg.norm(v, axis=1)]

        before = move(p - 2)
        after = move(p + 1)
        return np.c_[before, after - before]

    state = np.column_stack([base["full"], *fire])
    context = np.column_stack([state, *clouds])
    near = motion(first)
    far = motion(alt)
    both = np.c_[context, pool(k, np.c_[near, far, dist[row, first].clip(0, 1000) / 1000])]
    return dict(
        full=base["full"],
        fire=state,
        smoke=context,
        motion=both,
        lane=np.c_[both, pool(k, near * smoke[k, None])],
        other=np.c_[both, pool(k, far * smoke[k, None])],
    ), pre


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    variants, pre = features(d, h)
    rows = []
    for split in ("teams", "maps"):
        pred = {name: np.full(n, np.nan) for name in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            for name, x in variants.items():
                fit = LogisticRegression(C=0.1, max_iter=500).fit(x[a], y[a])
                assert fit.n_iter_.max() < 500 and np.isnan(pred[name][b]).all()
                pred[name][b] = fit.predict_proba(x[b])[:, 1]
        np.testing.assert_allclose(
            pred["full"], np.load(OUT / f"formdefense-{split}-local.npz")["full"], equal_nan=True
        )
        for name, control in [
            ("fire", "full"),
            ("smoke", "fire"),
            ("motion", "smoke"),
            ("lane", "motion"),
            ("lane", "other"),
            ("lane", "full"),
        ]:
            gain = np.where(pre[:n], (pred[control] - y[:n]) ** 2 - (pred[name] - y[:n]) ** 2, 0)
            assert np.isfinite(gain).all()
            rows.append(dict(split=split, model=name, control=control, **interval(dev, w, gain)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "lanewin.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
