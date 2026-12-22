"""Brookite. Price the pair's response at the post-kill pause.

Model round victory from team size, health, equipment, motion and
reports at the pause. Add the two players' actual branches in training
only. Integrate over held action forecasts before clipping. Diagnostic
observed rows alone use future information at scoring. Development.
"""

import numpy as np
import pandas as pd
from anatasescore16 import OUT, SPLIT, data, masks, read, stats
from brookitenet16 import path, target


def forecasts(z, s):
    now = z["pos"][:, 2]
    live = now[:, :, 5] > 0
    side = 2 * (z["i"][:, 0] < 5).astype(float) - 1

    def total(x):
        return (x * live).reshape(len(x), 2, 5).sum(2)

    count = total(live)
    hp = total(now[:, :, 5]) / 100
    gear = total(now[:, :, 7]) / 5000
    diff = count[:, 0] - count[:, 1]
    planted = now[:, :, 13].max(1)
    overview = np.column_stack(
        [
            count,
            diff,
            diff / (count.sum(1)),
            side,
            planted,
            side * planted,
            side * z["time"] / 90,
            hp,
            gear,
            total(now[:, :, 8] > 0),
            total(now[:, :, 14] > 0),
            gear / count.clip(1),
            hp / count.clip(1),
            count == 1,
            z["same"],
        ]
    )
    x = np.c_[overview, 0.25 * z["base"].mean(1), 0.25 * z["bearing"].mean(1)]
    y = z["win"].astype(float)
    tree = read(z, s, "screen", path)
    a = tree[:, :, 29:44].reshape(len(tree), 2, 5, 3)
    b = target(z)["screen"]
    book = dict(
        tree=np.concatenate([tree[:, :, :7], a.sum(2), tree[:, :, 49:54].sum(2, keepdims=True)], 2),
        observed=np.concatenate([z["label"], b.sum(2), (b.sum(3) * z["weights"]).sum(2, keepdims=True)], 2),
    )
    out = {}
    for u, b in zip(*z[s], strict=True):
        center = x[u].mean(0)
        scale = x[u].std(0).clip(0.15)
        a = np.c_[np.ones(len(x)), ((x - center) / scale).clip(-4, 4)]
        for full in (0, 7, 11):
            train = np.c_[a[u], 4 * book["observed"][u, :, :full].sum(1)] if full else a[u]
            penalty = 300 * np.eye(train.shape[1])
            penalty[0, 0] = 0
            w = np.linalg.solve(train.T @ train + penalty, train.T @ (y[u] - 0.5))
            baseline = 0.5 + a[b] @ w[: a.shape[1]]
            if full:
                for k, p in book.items():
                    val = baseline + 4 * p[b, :, :full].sum(1) @ w[a.shape[1] :]
                    out.setdefault(k + ("_action" if full == 7 else ""), np.zeros(len(x)))[b] = val.clip(0, 1)
            else:
                out.setdefault("direct", np.zeros(len(x)))[b] = baseline.clip(0, 1)
    return out


def main():
    z = data()
    rows = []
    for s in SPLIT:
        p = forecasts(z, s)
        for tag, ix in masks(z).items():
            for model, ref in [
                ("tree", "direct"),
                ("tree", "tree_action"),
                ("observed", "observed_action"),
                ("observed", "direct"),
            ]:
                u, w = [(p[k][ix] - z["win"][ix]) ** 2 for k in (model, ref)]
                rows.append(
                    dict(
                        split=s,
                        scope=tag,
                        model=model,
                        ref=ref,
                        n=len(u),
                        score=u.mean(),
                        base=w.mean(),
                        gain=(w - u).mean(),
                        **stats(z["frame"][ix], w - u),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "brookitewin.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and model=='tree' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
