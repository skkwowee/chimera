"""Conditional diagnostic of teammate spacing when all ten remain active."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, weights
from withinteam15 import centered, features


def inputs(d, h, r, prev):
    base = features(d, h, r, prev)
    static = base["static"]
    change = base["change"][:, :, static.shape[2] :]
    pos = h[:, -1, :, :3]
    other = pos.reshape(-1, 2, 5, 3)
    centroid = other.mean(2, keepdims=True)
    cols = []
    for lag in (6, 14):
        step = other - h[:, lag, :, :3].reshape(other.shape)
        for ref in (centroid, centroid[:, ::-1]):
            delta = ref - other
            projected = (step * delta).sum(-1) / np.linalg.norm(delta, axis=-1).clip(min=1)
            cols.append(projected.reshape(-1, 10, 1))
    motion = np.concatenate([change, *cols], 2)
    peer = np.roll(motion.reshape(len(d), 2, 5, -1), 1, axis=2).reshape(motion.shape)
    return dict(
        static=static,
        change=base["change"],
        peer=np.concatenate([static, peer], 2),
        moving=np.concatenate([static, motion], 2),
    )


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, g = windows(d, h)
    fields = inputs(d, h, r, prev)
    nxt = np.full(len(d), -1)
    nxt[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    before = centered(r[:, -1, :, 0].astype(float))
    rows = []
    later = np.arange(len(d))
    for horizon in (5, 10):
        later = np.where(later >= 0, nxt[later], -1)
        valid = g["quiet"] & (later >= 0) & (h[later, -1, :, 5] > 0).all(1)
        np.testing.assert_array_equal(d.seconds.to_numpy()[later[valid]] - d.seconds.to_numpy()[valid], horizon)
        target = before[later]
        for split in ("teams", "maps"):
            pred = {k: np.full((n, 10), np.nan) for k in fields}
            for f in range(8):
                tr, te = partition(d, f)
                for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[valid[tr] & ~same[tr]]
                    test = te[valid[te] & (same[te] if name else True)]
                    if not len(test):
                        continue
                    assert np.isin(later[train], tr).all() and np.isin(later[test], te).all()
                    assert not same[train].any()
                    for k, z in fields.items():
                        model = HistGradientBoostingRegressor(
                            max_iter=40,
                            max_leaf_nodes=7,
                            min_samples_leaf=150,
                            early_stopping=False,
                            l2_regularization=8,
                            random_state=15,
                        )
                        model.fit(z[train].reshape(-1, z.shape[2]), target[train].ravel())
                        pred[k][test] = centered(model.predict(z[test].reshape(-1, z.shape[2])).reshape(-1, 10))
                print(horizon, split, f, flush=True)
            np.savez(DEST / f"relativegap-{split}-{horizon}-local.npz", **pred)
            pred["persist"] = before[:n]
            mask = valid[:n]
            frame = dev[mask]
            assert all(np.isfinite(v[mask]).all() for v in pred.values())
            for sample, w in [("balanced", weights(frame)), ("window", np.full(len(frame), 1 / len(frame)))]:
                loss = {k: ((z[mask] - target[:n][mask]) ** 2).mean(1) for k, z in pred.items()}
                for a, b in [("persist", "static"), ("static", "moving"), ("peer", "moving"), ("change", "moving")]:
                    old, new = loss[a], loss[b]
                    rows.append(
                        dict(
                            split=split,
                            horizon=horizon,
                            sample=sample,
                            windows=len(frame),
                            control=a,
                            recipe=b,
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "relativegap.csv", index=False)
    print(table[table["sample"] == "window"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
