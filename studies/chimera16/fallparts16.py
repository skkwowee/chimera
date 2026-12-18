"""Refit each conditional value ablation, freezing opening probabilities and side risk."""

import numpy as np
import pandas as pd
from fallvalue16 import GROUP, OUT, I, development, folds, interval, load_forecasts, score, value_inputs, weights
from sklearn.linear_model import LogisticRegression


def variants():
    groups = dict(
        range=[1, 2, 13, 22],
        spot=[3, 4],
        health=[5, 6],
        gear=[7, 8],
        aim=[10, 11, 12, 13, 14, 15],
        support=list(range(16, 23)),
        visibility=[21, 22],
    )
    allcols = np.arange(23)
    yield "full", allcols
    for name, cols in groups.items():
        yield "no_" + name, np.setdiff1d(allcols, cols)
        yield "only_" + name, np.unique([0, 9, *cols])


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    valid, r, e, state, extra = value_inputs(d, h)
    sign = np.where(I < 5, 1.0, -1.0)
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        base = np.load(OUT / f"fallcredit-{split}-local.npz")
        counts = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        mass = counts[:, GROUP].sum(2)[:, ::-1, None, None]

        def scale(p, mass=mass):
            a = p.reshape(n, 2, 5, 5).astype(float)
            return a * mass / a.sum((2, 3), keepdims=True).clip(min=1e-30)

        diff = (scale(np.load(OUT / f"fallpair-{split}-local.npz")["actual"]) - scale(valid[:n])).reshape(n, 50)
        preds = {}
        for key, cols in variants():
            z = extra[r, e][:, cols]
            x = np.column_stack([state[r], z, z * sign[e, None]])
            shift = np.full(n, np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                ok = np.isin(r, tr)
                model = LogisticRegression(C=0.25, max_iter=300).fit(x[ok], d.win.to_numpy()[r[ok]])
                b = model.coef_[0]
                m = state.shape[1]
                intercept = state[te] @ b[:m] + model.intercept_[0]
                slopes = b[m : m + len(cols)] + sign[:, None] * b[m + len(cols) :]
                logit = intercept[:, None] + np.einsum("ijk,jk->ij", extra[te][:, :, cols], slopes)
                shift[te] = (diff[te] / (1 + np.exp(-logit))).sum(1)
            assert np.isfinite(shift).all()
            p = np.clip(base["base"] + shift, 0, 1)
            if key == "full":
                np.testing.assert_allclose(p, base["pred"], atol=1e-8)
                p = base["pred"]
            preds[key] = p
            a, b = (base["pred"] - y) ** 2, (p - y) ** 2
            rows.append(
                dict(
                    split=split,
                    variant=key,
                    brier=w @ b,
                    gain_over_counts=w @ ((base["base"] - y) ** 2 - b),
                    ece=score(p, y, w)["ece"],
                    **interval(dev, w, a - b),
                )
            )
        np.savez(OUT / f"fallparts-{split}-local.npz", **preds)
        print(split, flush=True)
    t = pd.DataFrame(rows)
    print(t[t.split == "maps"].round(7).to_string(index=False))
    t.to_csv(OUT / "fallparts.csv", index=False)


if __name__ == "__main__":
    main()
