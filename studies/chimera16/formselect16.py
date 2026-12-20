"""Select team spacing thresholds using only inner series residuals of direct preplant fits."""

import numpy as np
import pandas as pd
from formowner16 import features as owner
from formrange16 import features as ranges
from formwin16 import design
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression


def candidates(d, h):
    cache = np.load(OUT / "focuswall-local.npz")
    r, j = cache["r"], cache["j"]
    v = owner(h, r, j)
    x = ranges(h, r, j)
    v.update({k: x[k] for k in ("isotropic", "nearest", "ray1000", "ray1500", "ray3000", "ray4000")})
    np.testing.assert_allclose(v["actual"], x["ray2000"])

    def sides(values):
        return np.bincount(2 * r + j // 5, weights=values, minlength=2 * len(d)).reshape(-1, 2)

    count = sides(np.ones(len(r)))
    present = count > 0

    def signal(values):
        a = present[..., None] * values
        return a[:, 0] - a[:, 1]

    opts = dict(count=signal(np.ones((*count.shape, 1))))
    for k, z in v.items():
        avg = sides(z) / count.clip(min=1)
        opts[k] = signal(2 * (avg[..., None] >= np.arange(1, 10) / 10) - 1)
        opts[k + "_smooth"] = signal(2 * avg[..., None] - 1)
        if k == "actual":
            opts["fixed"] = opts[k][:, 4:5]
            opts["smooth"] = signal(2 * avg[..., None] - 1)
    for side in (0, 1):
        active = (count[:, side] > 0) & (count[:, 1 - side] == 0)
        opts["smooth_side" + str(side)] = opts["smooth"] * active[:, None]
    opts["search"] = np.column_stack([opts[k] for k in ("ray1000", "ray1500", "actual", "ray3000", "ray4000")])
    return opts, count


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    state, pre, _ = design(d, h)
    x = state["state"]
    y = d.win.to_numpy(dtype=float)
    opts, count = candidates(d, h)
    w = weights(dev)
    rows = []
    choices = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        statepred = np.load(OUT / f"formwin-{split}-local.npz")["state"]
        adjustment = {k: np.zeros(n) for k in opts}
        seen = np.zeros(n, int)
        for fold, (_, _, tr, te) in enumerate(folds(d, split == "maps")):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            g = pd.factorize(d.series.iloc[a], sort=True)[0] % 3
            pred = np.full(len(a), np.nan)
            for i in range(3):
                u, v = a[g != i], a[g == i]
                assert not set(d.series.iloc[u]) & set(d.series.iloc[v])
                model = LogisticRegression(C=0.1, max_iter=500).fit(x[u], y[u])
                assert model.n_iter_.max() < 500
                pred[g == i] = model.predict_proba(x[v])[:, 1]
            assert np.isfinite(pred).all()
            seen[b] += 1
            wt = weights(d.iloc[a].reset_index(drop=True))
            for k, z in opts.items():
                u = z[a]
                # Ridge shrinkage equivalent to 1% of total training mass at unit magnitude.
                numerator = (wt * (y[a] - pred)) @ u
                denom = wt @ (u * u) + 0.01
                beta = (numerator / denom).clip(-0.05, 0.05)
                idx = np.argmax(2 * beta * numerator - beta**2 * denom)
                adjustment[k][b] = z[b, idx] * beta[idx]
                choices.append(dict(split=split, fold=fold, model=k, index=idx, coefficient=beta[idx], test=len(b)))
        np.testing.assert_array_equal(seen, pre[:n])
        np.savez(OUT / f"formselect-{split}-local.npz", **adjustment)
        for name, p in dict(incumbent=ref, direct=np.where(pre[:n], statepred, ref)).items():
            preds = {k: (p + delta).clip(0, 1) for k, delta in adjustment.items()}
            preds["none"] = p
            for k, ctrl in (
                [(k, "none") for k in opts]
                + [("smooth", k + "_smooth") for k in ("uniform", "rotate", "wrong", "prior", "isotropic")]
                + [("actual", k) for k in ("count", "isotropic", "prior", "rotate", "wrong", "uniform", "nearest")]
            ):
                q = preds[k]
                delta = (preds[ctrl] - y[:n]) ** 2 - (q - y[:n]) ** 2
                rows.append(
                    dict(
                        split=split,
                        reference=name,
                        model=k,
                        control=ctrl,
                        brier=w @ (q - y[:n]) ** 2,
                        ece=score(q, y[:n], w)["ece"],
                        logloss=-w @ np.log(np.where(y[:n], q, 1 - q).clip(1e-7)),
                        multiple=w @ (delta * (count[:n].sum(1) > 1)),
                        **interval(dev, w, delta),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formselect.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "formchoices.csv", index=False)
    print(
        out.query("reference=='incumbent' and model in ['actual','search','smooth','fixed','count']")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
