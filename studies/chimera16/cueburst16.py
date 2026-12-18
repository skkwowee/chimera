"""Is pre-shot pair information specific to new gunfire or sustained fights?"""

import numpy as np
import pandas as pd
from cueassist16 import design
from forkmix16 import fit
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, j, y, x = design(d, h)
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    fresh = ~(shots[r, :2, j] > 0).any(1)
    quiet = ~(shots[r, :2] > 0).any((1, 2))
    strong = x["strong"]
    pre = x["frozen"][:, -9:]
    alt = x["substitute"][:, -9:]
    post = x["post"][:, -9:]
    assert np.array_equal(strong, x["frozen"][:, :-9])
    # Add within-person nonlinearities to test whether pair products
    # simply help a linear model express nonlinear individual effects.
    a = np.c_[strong[:, -8:-6], strong[:, -15]]
    b = np.c_[strong[:, -6:-4], strong[:, -12]]

    def cross(u, v):
        return np.c_[u[:, 0, None].clip(0) * v, u[:, 1, None] * v, u[:, 2, None] * v]

    np.testing.assert_allclose(cross(a, b), pre)
    richer = np.c_[strong, cross(a, a), cross(b, b), abs(a[:, :2]), abs(b[:, :2])]

    def ranks(stamp, roster):
        enemy = np.arange(10) // 5 != j[:, None] // 5
        mask = enemy & (h[r, roster, :, 5] > 0)
        dist = np.linalg.norm(h[r, stamp, :, :3] - h[r, stamp, j, None, :3], axis=2)
        order = np.argsort(np.where(mask, dist, np.inf), axis=1)
        return order, np.take_along_axis(dist, order, 1)

    before, gap = ranks(-3, -3)
    after, _ = ranks(-2, -1)
    stable = (before[:, :3] == after[:, :3]).all(1) & (strong[:, -1] > 0)
    matched = stable & (gap[:, 2] - gap[:, 1] <= 400)
    np.testing.assert_array_equal(shots[r, 1, after[:, 0]] > 0, a[:, 2])
    np.testing.assert_array_equal(shots[r, 1, after[:, 1]] > 0, b[:, 2])
    models = dict(
        nofirepair=np.c_[richer, pre[:, :8]],
        onlyfire=np.c_[richer, pre[:, 8]],
        strong=strong,
        pre=x["frozen"],
        post=x["post"],
        alt=x["substitute"],
        solo=richer,
        joint=np.c_[richer, pre],
        swap=np.c_[richer, alt],
        later=np.c_[richer, post],
    )
    sub = r < n
    f = dev.iloc[r[sub]].reset_index(drop=True)
    rows = []
    coef = []
    names = ["retreat", "turn", "fire"]
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in models}
        swing = np.full(len(r), np.nan)
        for fold, (_, _, tr, te) in enumerate(folds(d, split == "maps")):
            train = np.isin(r, tr)
            t = np.flatnonzero(np.isin(r, te))
            if not len(t):
                continue
            for k, z in models.items():
                reg = LogisticRegression(C=0.25, max_iter=500).fit(z[train], y[train])
                pred[k][t] = reg.predict_proba(z[t])[:, 1]
                if k in ("pre", "joint"):
                    for i, c in enumerate(reg.coef_[0, -9:]):
                        coef.append(
                            dict(split=split, model=k, fold=fold, nearest=names[i // 3], second=names[i % 3], coef=c)
                        )
            win = abs(d.win.to_numpy()[r].astype(float) - j // 5)
            z = np.c_[x["base"], y]
            z[t, -1] = 1
            hi = fit(z, win, train, t)
            z[t, -1] = 0
            swing[t] = (hi - fit(z, win, train, t)) * np.where(j[t] < 5, 1, -1)
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        assert np.isfinite(swing[sub]).all()
        for group, sel in dict(
            all=sub,
            stable=sub & stable,
            matched=sub & matched,
            fresh=sub & fresh,
            repeat=sub & ~fresh,
            quiet=sub & quiet,
            exchange=sub & fresh & ~quiet,
            third=sub & (strong[:, -1] > 0),
        ).items():
            frame = f.iloc[np.flatnonzero(sel[sub])]
            for model, control in (
                ("onlyfire", "solo"),
                ("nofirepair", "solo"),
                ("pre", "strong"),
                ("post", "strong"),
                ("joint", "solo"),
                ("joint", "swap"),
                ("later", "solo"),
            ):
                u, v = pred[control][sel], pred[model][sel]
                delta = np.bincount(r[sel], weights=(v - u) * swing[sel], minlength=n)
                for task, table, target, p, q in (
                    ("damage", frame, y[sel].astype(float), u, v),
                    ("win", dev, dev.win.to_numpy(), ref, (ref + 0.5 * delta).clip(0, 1)),
                ):
                    w = weights(table)
                    loss = (p - target) ** 2
                    new = (q - target) ** 2
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            model=model,
                            control=control,
                            task=task,
                            n=len(table),
                            positive=target.sum(),
                            baseline=w @ loss,
                            brier=w @ new,
                            ece=score(q, target, w)["ece"],
                            **interval(table, w, loss - new),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "cueburst.csv", index=False)
    pd.DataFrame(coef).groupby(["split", "model", "nearest", "second"]).coef.agg(["mean", "min", "max"]).to_csv(
        OUT / "cuecoeff.csv"
    )


if __name__ == "__main__":
    main()
