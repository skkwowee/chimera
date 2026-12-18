"""Incremental defuse attempt and winner forecasts using sight over the planted objective."""

import numpy as np
import pandas as pd
from allocate16 import design, fit, predict
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    keep, live, _, state, features = design(h)
    ix = np.flatnonzero(keep[:n])
    g = np.load(OUT / "guardray-local.npz")
    t = np.load(OUT / "defusestart-local.npy")
    first = np.where(t > 0, t, 999).min(1)
    target = np.column_stack([t == first[:, None], first == 999]).astype(float)
    target /= target.sum(1, keepdims=True)
    y = d.win.to_numpy()
    clock = np.load(DEST / "clock_local.npy")
    dist = np.linalg.norm(h[:, -1, :5, :3] - clock[:, None, 1:], axis=2)
    near = np.exp(-dist / 500) * (h[:, -1, :5, 5] > 0)
    base = np.column_stack([state, near.sum(1), near.max(1), g["valid"][:, 0]])
    modes = {"base": base}
    for name, j in [("center", 0), ("offset", slice(1, 5))]:

        def counts(key, j=j):
            a = g[key][..., j].sum(2)
            return a.mean(2) if a.ndim == 3 else a

        ray = counts("rays")
        view = counts("possible")
        smoke = counts("smoke")
        modes[name] = np.column_stack(
            [base, ray[:, -1], view[:, -1], smoke[:, -1], view[:, 0], view.mean(1), ray[:, 0]]
        )
    w = weights(dev.iloc[ix])
    rows = []
    for split in ("maps", "teams"):
        pred = {}
        inc = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"][ix]
        for name, z in modes.items():
            x = np.concatenate([features["behavior"], np.broadcast_to(z[:, None], (len(d), 5, z.shape[1]))], 2)
            p = np.full((n, 6), np.nan)
            q = np.full(n, np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                a, b = tr[keep[tr]], te[keep[te]]
                if not len(b):
                    continue
                p[b] = predict(x[b], live[b], fit(x[a], live[a], target[a]))
                q[b] = LogisticRegression(C=0.25, max_iter=300).fit(z[a], y[a]).predict_proba(z[b])[:, 1]
            pred[name] = (p[ix], q[ix])
        for task in ("defuser", "round", "increment"):
            forecasts = {}
            loss = {}
            for key, (p, q) in pred.items():
                if task == "defuser":
                    loss[key] = ((p - target[ix]) ** 2).sum(1)
                else:
                    forecasts[key] = q if task == "round" else np.clip(inc + q - pred["base"][1], 0, 1)
                    loss[key] = (forecasts[key] - y[ix]) ** 2
            for key in ("base", "offset"):
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        windows=len(ix),
                        attempts=(first[ix] < 999).sum(),
                        brier=w @ loss["center"],
                        reference=w @ loss[key],
                        ece=score(forecasts["center"], y[ix], w)["ece"] if forecasts else np.nan,
                        **interval(dev.iloc[ix], w, loss[key] - loss["center"]),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "guardscore.csv", index=False)


if __name__ == "__main__":
    main()
