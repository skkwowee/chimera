"""Predict changes of pace by the current carrier and test direct outcome transfer."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts, windows
from leadcue16 import signals
from order16 import interval, weights
from plantbridge16 import predict
from plantcall16 import features
from plantrole16 import roles
from value16 import future


def targets(d, h, ix):
    nxt = future(windows(d, h)[0])[5][ix]
    ok = nxt >= 0
    np.testing.assert_array_equal(h[nxt[ok], 6, :, :6], h[ix[ok], -1, :, :6])
    assert (d.seconds.to_numpy()[nxt[ok]] - d.seconds.to_numpy()[ix[ok]] == 5).all()
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)

    def speed(x):
        return np.linalg.norm(np.diff(x, axis=1), axis=2).sum(1)

    prior = speed(h[ix, -3:, c, :2])
    out = {}
    for s in (1, 2):
        end = 6 + 2 * s
        use = ok.copy()
        use[ok] = h[nxt[ok], end, c[ok], 5] > 0
        change = np.zeros(len(ix))
        change[use] = speed(h[nxt[use], 6 : end + 1, c[use], :2]) / s - prior[use]
        out[f"brake{s}"] = (use, change <= -60)
        out[f"surge{s}"] = (use, change >= 60)
    allrows = np.ones(len(ix), bool)
    out["plant"] = (allrows, np.load(OUT / "plantregion-local.npz")["delay"][ix] <= 20)
    out["win"] = (allrows, d.win.to_numpy()[ix])
    return out


def main():
    d, h, _, _ = development()
    ix, order, xs = features(d, h)
    n = len(load_forecasts()[0])
    mask = ix < n
    z = signals(d, h, ix, order)
    move = np.c_[xs["full"], roles(d, h, ix, order)["move"]]
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    steps = np.linalg.norm(np.diff(h[ix, -5:, c, :2], axis=1), axis=2) / 125
    base = np.c_[move, steps, steps**2]
    vs = dict(move=base, **{k: np.c_[base, v] for k, v in z.items()})
    tasks = targets(d, h, ix)
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[ix[a]]) & set(d.series.iloc[ix[b]])
            for task, (valid, y) in tasks.items():
                train = a[valid[a]]
                for key, x in vs.items():
                    p = pred.setdefault(task + "_" + key, np.full(mask.sum(), np.nan))
                    assert np.isnan(p[b]).all()
                    p[b] = predict(x, y, train, b)[:, 1]
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"leadpace-{split}-local.npz", **pred)
        for task, (valid, y) in tasks.items():
            dev = d.iloc[ix[valid & mask]].reset_index(drop=True)
            w = weights(dev)
            truth = y[valid & mask]
            for key, ctrl in [
                ("team", "move"),
                ("own", "move"),
                ("own_step", "move"),
                ("own", "own_step"),
                ("team", "own"),
                ("team", "no_step"),
                ("actual", "nearest"),
                ("actual", "move"),
                ("actual", "team"),
                ("actual", "wrong"),
                ("actual", "lag"),
            ]:
                p, q = [pred[task + "_" + k][valid[mask]] for k in (key, ctrl)]
                loss = (p - truth) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=task,
                        model=key,
                        control=ctrl,
                        n=len(w),
                        events=truth.sum(),
                        rate=w @ truth,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(dev, w, (q - truth) ** 2 - loss),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "leadpace.csv", index=False)
    print(out.query("split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
