"""Evaluate responses to the actual pickup location versus a teammate's position."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def design(d, h):
    z = pd.read_pickle(OUT / "pickturn-local.pkl")
    z = z[z.alternate].copy()
    r = z.row.to_numpy()
    j = z.source.to_numpy()
    g = 7 - z.lag.to_numpy(dtype=int) // 32
    sound = np.load(OUT / "demosound-local.npz")["events"][r, g, j, 0]
    exact = (sound[:, 0] > 0) & (sound[:, 1] == z.lag.to_numpy() % 32) & (sound[:, 2] > 0)
    inside = exact & (sound[:, 2] >= z.distance.to_numpy())
    recency = np.exp(-z.lag.to_numpy() / 128)
    near = np.exp(-z.distance.to_numpy() / 700)
    sign = np.where(j < 5, -1, 1)

    def pool(*args):
        out = np.zeros((len(h), len(args)))
        np.add.at(out, r, np.column_stack(args) * sign[:, None] * recency[:, None])
        return out

    visible = ~z.blocked.to_numpy()
    loud = ~z.silent.to_numpy()
    shared = pool(near, near * loud, near * visible, inside, near * z.angle / 180, near * z.motion_before / 125)

    def turn(v):
        a = np.clip(np.asarray(v) / 30, -1, 1)
        return pool(near * a, near * loud * a, inside * a, inside * ~visible * a)

    basic = np.c_[context(d, h)[0], shared]
    features = {k: np.c_[basic, turn(v)] for k, v in [("actual", z.after), ("prior", z.before), ("peer", z.peer_after)]}
    return dict(base=basic, **features), z, inside, exact


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    x, z, inside, exact = design(d, h)
    y = d.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        p = {k: np.full(n, np.nan) for k in x}
        for _, _, tr, te in folds(d, split == "maps"):
            for k, a in x.items():
                model = LogisticRegression(C=0.15, max_iter=400).fit(a[tr], y[tr])
                p[k][te] = model.predict_proba(a[te])[:, 1]
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        affected = np.unique(z.row[z.row < n])
        for k in ("base", "prior", "peer"):
            for task in ("direct", "adjust"):
                before, after = (
                    (p[k], p["actual"]) if task == "direct" else (base, (base + 0.5 * (p["actual"] - p[k])).clip(0, 1))
                )
                u = (before - y[:n]) ** 2
                v = (after - y[:n]) ** 2
                rows.append(
                    dict(
                        split=split,
                        control=k,
                        task=task,
                        windows=len(affected),
                        matched=z.event[(z.row < n) & exact].nunique(),
                        inside=z.event[(z.row < n) & inside].nunique(),
                        baseline=w @ u,
                        brier=w @ v,
                        ece=score(after, y[:n], w)["ece"],
                        affected_gain=(u - v)[affected].mean(),
                        **interval(dev, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "pickvalue.csv", index=False)


if __name__ == "__main__":
    main()
