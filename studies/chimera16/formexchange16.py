"""Can spacing during recent gunfire predict nearer outcomes on active preplant windows?"""

import numpy as np
import pandas as pd
from formselect16 import candidates
from formwin16 import design
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights


def outcomes(d):
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    hit = np.where((gun > 0) & (gun <= 128), gun, 999).reshape(len(d), 2, 50).min(2)
    death = np.load(OUT / "outcomes-local.npz")["when"]
    loss = np.where((death > 0) & (death <= 320), death, 999).reshape(len(d), 2, 5).min(2)
    return dict(
        t_hits=hit[:, 0] < hit[:, 1],
        ct_hits=hit[:, 1] < hit[:, 0],
        t_lost=loss[:, 0] < loss[:, 1],
        ct_lost=loss[:, 1] < loss[:, 0],
        t_win=d.win.to_numpy(),
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    state, pre, active = design(d, h)
    opts, count = candidates(d, h)
    assert np.array_equal(active, count.any(1))
    use = np.flatnonzero(pre & active)
    names = outcomes(d)
    y = np.column_stack(list(names.values())).astype(float)
    keys = ["actual", "prior", "wrong", "uniform", "isotropic", "rotate"]
    x = np.column_stack([state["state"], *[opts[k + "_smooth"] for k in keys]])
    width = state["state"].shape[1]
    idx = np.arange(width)
    variants = {"base": idx, **{k: np.r_[idx, width + i] for i, k in enumerate(keys)}}
    ix = use[use < n]
    f = d.iloc[ix].reset_index(drop=True)
    w = weights(f)
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full((len(ix), len(names)), np.nan) for k in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a = use[np.isin(use, tr)]
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[ix[b]])
            center = x[a].mean(0)
            sd = x[a].std(0).clip(min=0.01)
            z = (x[a] - center) / sd
            query = (x[ix[b]] - center) / sd
            avg = y[a].mean(0)
            gram = z.T @ z + 300 * np.eye(x.shape[1])
            rhs = z.T @ (y[a] - avg)
            for k, cols in variants.items():
                beta = np.linalg.solve(gram[np.ix_(cols, cols)], rhs[cols])
                pred[k][b] = (avg + query[:, cols] @ beta).clip(0, 1)
        assert all(np.isfinite(v).all() for v in pred.values())
        for t, label in enumerate(names):
            truth = y[ix, t]
            for ctrl in ["base", "prior", "wrong", "uniform", "isotropic", "rotate"]:
                p, q = pred["actual"][:, t], pred[ctrl][:, t]
                loss = (truth - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=label,
                        control=ctrl,
                        n=len(ix),
                        events=truth.sum(),
                        rate=w @ truth,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(f, w, (truth - q) ** 2 - loss),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formexchange.csv", index=False)
    print(out.query("control=='base'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
