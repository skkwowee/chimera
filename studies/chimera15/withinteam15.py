"""Predict 30-second deviations from teammate averages in quiet five-versus-five scenes."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, weights


def centered(a):
    z = a.reshape(len(a), 2, 5, -1)
    return (z - z.mean(2, keepdims=True)).reshape(a.shape)


def features(d, h, r, prev):
    now = h[:, -1]
    resources = now[:, :, 5:9]
    base = np.concatenate([resources, centered(resources)], 2)
    clock = np.broadcast_to(d.seconds.to_numpy()[:, None, None], (len(d), 10, 1))
    side = np.broadcast_to(np.arange(10)[None, :, None] // 5, clock.shape)
    base = np.concatenate([base, clock, side], 2)
    near = r[:, -1, :, :4]
    pos = now[:, :, :3]
    move = np.concatenate(
        [np.linalg.norm(pos - h[:, t, :, :3], axis=2, keepdims=True) for t in (0, 6, 14)] + [now[:, :, 10:13]], 2
    )
    roles = np.zeros((len(d), 10, 1 + near.shape[2] + move.shape[2]))
    rounds = d["round"].to_numpy()
    seconds = d.seconds.to_numpy()
    for ix in d.groupby(["series", "demo"]).indices.values():
        for k in np.unique(rounds[ix]):
            if k > 24:
                continue
            past = ix[(rounds[ix] < k) & ((rounds[ix] - 1) // 12 == (k - 1) // 12) & (seconds[ix] <= 30)]
            if not len(past):
                continue
            cur = ix[rounds[ix] == k]
            active = now[past, :, 5] > 0
            old = np.concatenate([near[past], move[past]], 2)
            roles[cur, :, 0] = active.mean(0)
            roles[cur, :, 1:] = (old * active[:, :, None]).sum(0) / active.sum(0).clip(min=1)[:, None]

    def add(*args):
        return np.concatenate(args, 2).astype(np.float32)

    static = add(base, roles, near, centered(near))
    return dict(
        resources=base,
        prior=add(base, roles),
        stale=add(base, roles, near[prev], centered(near[prev]), move[prev]),
        static=static,
        current=add(static, move),
        change=add(static, move, near - near[prev]),
    )


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    prev, g = windows(d, h)
    q = g["quiet"]
    n = len(dev)
    assert (prev[q] >= 0).all()
    fields = features(d, h, r, prev)
    ticks = np.load(DEST / "firsttick_local.npy")[:, :10]
    y = centered(((ticks > 0) & (ticks <= 1920)).astype(float))
    first = dev[q[:n]].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full((n, 10), np.nan) for k in fields}
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[q[tr] & ~same[tr]]
                test = te[q[te] & (same[te] if name else True)]
                if not len(test):
                    continue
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
                    model.fit(z[train].reshape(-1, z.shape[2]), y[train].ravel())
                    pred[k][test] = centered(model.predict(z[test].reshape(-1, z.shape[2])).reshape(-1, 10))
            print(split, f, flush=True)
        pred["zero"] = np.zeros((n, 10))
        pred["neural"] = centered(
            np.load(DEST / f"exitcurve{'maps' if split == 'maps' else ''}-local-moving.npy")[:, :, 2].astype(float)
        )
        for z in pred.values():
            np.testing.assert_allclose(z[q[:n]].reshape(-1, 5).sum(1), 0, atol=1e-8)
        np.savez(DEST / f"withinteam-{split}-local.npz", **pred)
        for sample, frame in dict(first=first, window=dev[q[:n]]).items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
            loss = {k: ((z[ix] - y[ix]) ** 2).mean(1) for k, z in pred.items()}
            for a, b in [
                ("zero", "neural"),
                ("zero", "resources"),
                ("resources", "prior"),
                ("prior", "static"),
                ("stale", "current"),
                ("static", "current"),
                ("current", "change"),
                ("neural", "change"),
            ]:
                old, new = loss[a], loss[b]
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    report = pd.DataFrame(rows)
    report.to_csv(DEST / "withinteam.csv", index=False)
    print(report[report["sample"] == "first"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
