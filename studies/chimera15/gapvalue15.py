"""Does predicted separation of particular players improve advantage estimates?"""

import numpy as np
import pandas as pd
from firstweight15 import interval
from relativegap15 import inputs
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, weights
from widest15 import distribution


def tree():
    return HistGradientBoostingRegressor(
        max_iter=40, max_leaf_nodes=5, min_samples_leaf=100, early_stopping=False, l2_regularization=8, random_state=15
    )


def estimate(d, x, truth, tr, te):
    # Split series for inner predictions, never allowing another window from the same round.
    pred = np.full((len(d), 2, 5), np.nan)

    def fit(train, test):
        assert not set(d.series.iloc[train]) & set(d.series.iloc[test])
        sub = train[truth[train, 0, 5] < 0.5]
        flat = x[sub].reshape(-1, x.shape[-1])
        model = tree().fit(flat, truth[sub, :, :5].ravel())
        raw = model.predict(x[test].reshape(-1, x.shape[-1])).reshape(-1, 2, 5).clip(0.005, 0.995)
        pred[test] = raw / raw.sum(2, keepdims=True)

    fold = pd.factorize(d.series.iloc[tr], sort=True)[0] % 3
    for k in range(3):
        fit(tr[fold != k], tr[fold == k])
    fit(tr, te)
    np.testing.assert_allclose(pred[np.r_[tr, te]].sum(2), 1)
    return pred


def combine(base, z, p):
    centered = z - z.mean(2, keepdims=True)
    rel = (centered * p[:, :, :, None]).sum(2)
    return np.column_stack([base, rel[:, 0], rel[:, 1], rel[:, 0] - rel[:, 1], p.max(2)])


def main(extra=None, prefix="gapvalue"):
    from features14 import development, make_blocks

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    prev, g = windows(d, h)
    q = g["quiet"]
    n = len(dev)
    first = dev[q[:n]].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    nxt = np.full(len(d), -1)
    nxt[prev[prev >= 0]] = np.flatnonzero(prev >= 0)
    later = np.where(nxt >= 0, nxt[nxt], -1)
    active = (later >= 0) & (h[later, -1, :, 5] > 0).all(1)
    gap = r[:, -1, :, 0]
    truth = distribution(gap[np.maximum(later, 0)], active)
    now = distribution(gap, np.ones(len(d), bool))[:, :, :5]
    x = inputs(d, h, r, prev)["moving"]
    blocks = make_blocks(d, h, r)
    z = np.concatenate(
        [
            h[:, -1, :, 5:9],
            r[:, -1],
            r[:, -1] - r[:, 6],
            np.linalg.norm(h[:, -1, :, :3] - h[:, 6, :, :3], axis=-1, keepdims=True),
        ],
        2,
    ).reshape(len(d), 2, 5, -1)
    base = np.column_stack([blocks[k] for k in ("state", "phase", "economy", "motion", "route")])
    ticks = np.load(DEST / "firsttick_local.npy")[:, :10]
    exits = ((ticks > 0) & (ticks <= 1920)).reshape(len(d), 2, 5).sum(2)
    y = dict(win=d.win.to_numpy(), net=exits[:, 1] - exits[:, 0])
    rows = []
    for split in ("teams", "maps"):
        out = {task: {} for task in y}
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[q[tr] & ~same[tr]]
                test = te[q[te] & (same[te] if name else True)]
                if not len(test):
                    continue
                assert not same[train].any() and np.isin(later[train[active[train]]], tr).all()
                p = estimate(d, x, truth, train, test)
                fields = dict(
                    base=base,
                    confidence=np.column_stack([base, p.max(2)]),
                    anonymous=np.column_stack([base, np.sort(p, axis=2).reshape(len(d), -1)]),
                    assigned=combine(base, z, p)[:, :-2],
                    summary=np.column_stack(
                        [base, *[f(z, axis=2).reshape(len(d), -1) for f in (np.mean, np.min, np.max)]]
                    ),
                    current=combine(base, z, now),
                    peer=combine(base, z, np.roll(p, 1, axis=2)),
                    forecast=combine(base, z, p),
                )
                if extra is not None:
                    fields = extra(base, z, p)
                for task, target in y.items():
                    for key, field in fields.items():
                        if key not in out[task]:
                            out[task][key] = np.full(n, np.nan)
                        out[task][key][test] = tree().fit(field[train], target[train]).predict(field[test])
            print(split, f, flush=True)
        for task, pred in out.items():
            if task == "win":
                pred = {k: v.clip(0.005, 0.995) for k, v in pred.items()}
            assert all(np.isfinite(v[q[:n]]).all() for v in pred.values())
            np.savez(DEST / f"{prefix}-{split}-{task}-local.npz", **pred)
            for sample, frame in dict(first=first, window=dev[q[:n]]).items():
                ix = dev.index.get_indexer(frame.index)
                w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
                loss = {k: (v[ix] - y[task][ix]) ** 2 for k, v in pred.items()}
                for a in pred:
                    if a == "forecast":
                        continue
                    old, new = loss[a], loss["forecast"]
                    rows.append(
                        dict(
                            split=split,
                            sample=sample,
                            task=task,
                            windows=len(ix),
                            control=a,
                            recipe="forecast",
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    report = pd.DataFrame(rows)
    report.to_csv(DEST / f"{prefix}.csv", index=False)
    print(report.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
