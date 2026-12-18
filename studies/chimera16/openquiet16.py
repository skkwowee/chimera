"""Specialize the race to the first discharge after all ten have been silent for 500 ms."""

import numpy as np
import pandas as pd
import torch
from history16 import OUT, development, folds, load_forecasts
from openrace16 import inputs, targets, train
from openscore16 import shooter, side, success
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live, x, models, mask = inputs(h)
    quiet = ~np.load(OUT / "fireclock-local.npz")["counts"][:, -1].any(1)
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    rays = np.load(OUT / "fineray-local.npy")[:, i, j, 0]
    diff = z[:, -1, j, :2] - z[:, -1, i, :2]
    goal = np.degrees(np.arctan2(diff[..., 1], diff[..., 0]))

    def aim(t):
        return np.exp(-abs((goal - z[:, t, i, 3] + 180) % 360 - 180) / 10) * live[:, j]

    a = aim(-1)
    gain = (a - aim(-2)) * (z[:, -2, i, 5] > 0)
    extra = np.dstack(
        [a.max(2), gain.max(2), *(v.max(2) for t in [0, 1] for v in (rays[..., t] * a, rays[..., t] * gain))]
    )
    peer = extra[np.arange(len(x))[:, None], peer_index(live)]
    fields = np.dstack([x, extra, peer]).astype("f")
    keys = ["base", "joint", "track", "peer"]
    masks = np.stack(
        [
            np.r_[
                mask[models.index("base" if k == "base" else "joint")],
                np.full(6, k == "track"),
                np.full(6, k == "peer"),
            ]
            for k in keys
        ]
    )
    y = targets()[0]

    def gpu(a):
        return torch.as_tensor(a, device="cuda")

    a, b, c, m = map(gpu, [fields, live, y, masks.repeat(2, axis=0).astype("f")])
    state = context(d, h)[1]
    actual = side(y)
    rows = []
    ix = np.flatnonzero(quiet[:n])
    f = dev.iloc[ix]
    w = weights(f)
    for split in ("maps", "teams"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        value = np.full((n, 5), np.nan)
        out = np.full((n, len(keys), 21), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            u, v = tr[quiet[tr]], te[quiet[te]]
            if len(v):
                reg = LogisticRegression(C=0.25, max_iter=400).fit(np.c_[state[u], actual[u]], d.win.to_numpy()[u])
                for k in range(5):
                    value[v, k] = reg.predict_proba(np.c_[state[v], np.tile(np.eye(5)[k], (len(v), 1))])[:, 1]
                out[v] = train(a, b, c, m, u, v)
        pred = {k: out[ix, l] for l, k in enumerate(keys)}
        pred["pooled"] = np.load(OUT / f"openrace-{split}-local.npz")["joint"][ix]
        assert np.isfinite(out[ix]).all()
        for model, key in [
            ("joint", "pooled"),
            ("joint", "base"),
            ("track", "joint"),
            ("track", "peer"),
            ("track", "pooled"),
        ]:
            q = ref.copy()
            q[ix] = (q[ix] + 0.5 * ((side(pred[model]) - side(pred[key])) * value[ix]).sum(1)).clip(0, 1)
            target = dev.win.to_numpy()
            ww = weights(dev)
            loss = (ref - target) ** 2
            new = (q - target) ** 2
            rows.append(
                dict(
                    split=split,
                    task="win",
                    model=model,
                    control=key,
                    baseline=ww @ loss,
                    brier=ww @ new,
                    ece=score(q, target, ww)["ece"],
                    **interval(dev, ww, loss - new),
                )
            )
            for task, fn in [("first", shooter), ("success", success)]:
                truth = fn(y[ix])
                loss = ((fn(pred[key]) - truth) ** 2).sum(1)
                new = ((fn(pred[model]) - truth) ** 2).sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        control=key,
                        baseline=w @ loss,
                        brier=w @ new,
                        **interval(f, w, loss - new),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "openquiet.csv", index=False)


if __name__ == "__main__":
    main()
