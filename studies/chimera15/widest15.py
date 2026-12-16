"""Predict the most separated teammate or absence of an intact ten-player sample."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from relativegap15 import inputs
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, weights


def distribution(gap, active):
    g = gap.reshape(-1, 2, 5)
    far = g == g.max(2, keepdims=True)
    p = far / far.sum(2, keepdims=True) * active[:, None, None]
    return np.concatenate([p, 1 - p.sum(2, keepdims=True)], 2)


def targets(d, h, r):
    prev, _ = windows(d, h)
    nxt = np.full(len(d), -1)
    nxt[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    all_live = (h[:, -1, :, 5] > 0).all(1)
    gap = r[:, -1, :, 0]
    later = np.arange(len(d))
    out = []
    for horizon in (5, 10):
        later = np.where(later >= 0, nxt[later], -1)
        active = (later >= 0) & all_live[later]
        assert not (active & ~all_live).any()
        np.testing.assert_array_equal(d.seconds.to_numpy()[later[active]] - d.seconds.to_numpy()[active], horizon)
        out.append([distribution(gap[np.maximum(later, 0)], active), distribution(gap, active)])
    t = np.stack(out, axis=1).transpose(2, 0, 1, 3, 4)
    t[~all_live] = 0
    np.testing.assert_allclose(t[:, 0, :, :, 5], t[:, 1, :, :, 5], atol=1e-6)
    return t


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, g = windows(d, h)
    q = g["quiet"]
    fields = inputs(d, h, r, prev)
    nxt = np.full(len(d), -1)
    nxt[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    gap = r[:, -1, :, 0]
    rows = []
    first = dev[q[:n]].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    later = np.arange(len(d))
    for horizon in (5, 10):
        later = np.where(later >= 0, nxt[later], -1)
        active = (later >= 0) & (h[later, -1, :, 5] > 0).all(1)
        t = distribution(gap[np.maximum(later, 0)], active)
        np.testing.assert_allclose(t.sum(2), 1)
        np.testing.assert_array_equal((t[:, :, 5] > 0.5).all(1), ~active)
        for split in ("teams", "maps"):
            pred = {k: np.full((n, 2, 6), np.nan) for k in fields}
            for f in range(8):
                tr, te = partition(d, f)
                for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[q[tr] & ~same[tr]]
                    test = te[q[te] & (same[te] if name else True)]
                    if not len(test):
                        continue
                    assert not same[train].any() and np.isin(later[train[active[train]]], tr).all()
                    # Hold the probability of an intact future sample fixed across identity models.
                    static = fields["static"]
                    scene = np.concatenate([static.min(1), static.mean(1), static.max(1)], 1)

                    def tree():
                        return HistGradientBoostingRegressor(
                            max_iter=40,
                            max_leaf_nodes=7,
                            min_samples_leaf=100,
                            early_stopping=False,
                            l2_regularization=8,
                            random_state=15,
                        )

                    keep = tree().fit(scene[train], active[train].astype(float)).predict(scene[test]).clip(0.005, 0.995)
                    sub = train[active[train]]
                    for k, z in fields.items():
                        model = tree().fit(z[sub].reshape(-1, z.shape[2]), t[sub, :, :5].ravel())
                        p = model.predict(z[test].reshape(-1, z.shape[2])).reshape(-1, 2, 5).clip(0.005, 0.995)
                        pred[k][test, :, :5] = p / p.sum(2, keepdims=True) * keep[:, None, None]
                        pred[k][test, :, 5] = 1 - keep[:, None]
                print(split, horizon, f, flush=True)
            uniform = pred["moving"].copy()
            uniform[:, :, :5] = uniform[:, :, :5].mean(2, keepdims=True)
            pred["uniform"] = uniform
            for v in pred.values():
                np.testing.assert_allclose(v[q[:n]].sum(2), 1)
            np.savez(DEST / f"widest-{split}-{horizon}-local.npz", **pred)
            for sample, frame in dict(first=first, window=dev[q[:n]]).items():
                ix = dev.index.get_indexer(frame.index)
                w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
                loss = {k: ((z[ix] - t[ix]) ** 2).sum(2).mean(1) for k, z in pred.items()}
                for a in ("uniform", "static", "peer", "change"):
                    old, new = loss[a], loss["moving"]
                    rows.append(
                        dict(
                            split=split,
                            horizon=horizon,
                            sample=sample,
                            windows=len(ix),
                            intact=active[ix].sum(),
                            control=a,
                            recipe="moving",
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    report = pd.DataFrame(rows)
    report.to_csv(DEST / "widest.csv", index=False)
    print(report[report["sample"] == "first"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
