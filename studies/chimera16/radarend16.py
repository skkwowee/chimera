"""Development forecasts of four mutually exclusive preplant paths in 20 s.

Class 0 still playing without a plant, 1 plant by cutoff (including
rounds which have already ended after planting), 2 CT round end without
plant, 3 T round end without plant. T round end is a separate route to
an early T success, though the plant forecast remains separately scored.
The survival tree is a chain of conditional binary regressions. Training
uses realized events only on outer training series. Predict every branch
before combining with a held first-death distribution, even where
a plant may have happened before that death.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from gapdouble16 import setup
from radarwin16 import OUT, development, folds, grid, load_forecasts, mass, opening, transfer
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def labels(d, r, seconds=20):
    y = d.win.to_numpy()[r].astype(int)
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    stop = round_limits(d)[r] / 64
    assert (delay > 0).all() and (stop >= 0).all()
    assert not (np.isfinite(delay) & (delay > stop)).any()
    q = np.select([delay <= seconds, stop <= seconds], [1, 2 + y], default=0)
    return q, y


def fit(x, q, y, event, a, b):
    train = x[np.flatnonzero(a), q[a]]
    keep = np.ptp(train, axis=0) > 0
    sc = StandardScaler().fit(train[:, keep])
    tr = sc.transform(train[:, keep])
    test = sc.transform(x[b][:, :, keep].reshape(-1, keep.sum()))
    group = event[a]
    winner = y[a]
    plant = group == 1
    early = group >= 2

    def estimate(label, mask=None):
        if mask is None:
            mask = np.ones(len(tr), bool)
        model = LogisticRegression(C=0.03, solver="newton-cholesky", max_iter=100).fit(tr[mask], label[mask])
        assert model.n_iter_.max() < 100
        return model.predict_proba(test)[:, 1]

    p = estimate(plant)
    end = estimate(early, ~plant)
    t = estimate(winner, early)
    prob = np.column_stack([(1 - p) * (1 - end), p, (1 - p) * end * (1 - t), (1 - p) * end * t])
    np.testing.assert_allclose(prob.sum(1), 1)
    # Model round value within each non-terminal state, with and without shared coefficients.
    model = LogisticRegression(C=0.03, solver="newton-cholesky", max_iter=100)
    model.fit(np.c_[tr[~early], 3 * plant[~early]], winner[~early])
    assert model.n_iter_.max() < 100
    base = test @ model.coef_[0, :-1] + model.intercept_[0]
    shared = prob[:, 3] + prob[:, 0] * expit(base) + prob[:, 1] * expit(base + 3 * model.coef_[0, -1])
    separate = prob[:, 3] + prob[:, 0] * estimate(winner, group == 0) + prob[:, 1] * estimate(winner, plant)
    direct = estimate(winner)
    reach = estimate(plant | (group == 3))
    ct = estimate(group == 2)
    finish = estimate(group == 3)
    return np.c_[prob, shared, separate, direct, reach, ct, finish].reshape(b.sum(), -1, 10)


def estimate(d, n, r, x, live, q, event, y, split):
    use = (r >= n) == (split == "extra")
    direct = np.full((len(r), 1, 10), np.nan)
    scenario = np.full((len(r), 11, 10), np.nan)
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        a, b = np.isin(r, tr), np.isin(r, te)
        if b.any():
            assert np.isnan(scenario[b]).all()
            scenario[b] = fit(x, q, y, event, a, b)
            direct[b] = fit(x[:, :1], np.zeros_like(q), y, event, a, b)
    for v in (direct, scenario):
        assert np.array_equal(np.isfinite(v).all((1, 2)), use)
    out = dict(current=direct[use, 0])
    for key, weight in mass(split, r[use], live[use]).items():
        out[key] = (scenario[use] * weight[:, :, None]).sum(1)
    return out


def measures(v):
    return dict(
        paths=v[:, :4],
        plant=v[:, 1],
        entry=v[:, 1] + v[:, 3],
        stopped=v[:, 2],
        closed=v[:, 3],
        win=v[:, 4],
        splitwin=v[:, 5],
    )


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, live, forms = grid(d, h)
    event, y = labels(d, r)
    q = opening(h)[1][r] + 1
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        pred = estimate(d, n, r, forms["move"], live, q, event, y, split)
        with np.load(OUT / f"radarwin-{split}-local.npz") as old:
            np.testing.assert_array_equal(old["r"], idx)
            for key, tag in [("current", "move"), ("actual", "move_next")]:
                for j, metric in [(1, "plant"), (6, "win")]:
                    np.testing.assert_allclose(pred[key][:, j], old[metric + "_" + tag], atol=1e-8)
            prior = old["joint_move_next"]
        np.savez_compressed(OUT / f"radarend-{split}-local.npz", r=idx, **pred)
        z = event[use]
        diff = setup(d, idx)
        for task, target in dict(
            paths=np.eye(4)[z],
            plant=z == 1,
            entry=(z == 1) | (z == 3),
            stopped=z == 2,
            closed=z == 3,
            win=y[use],
            splitwin=y[use],
        ).items():
            val = {k: measures(p)[task] for k, p in pred.items()}
            if task in ("win", "splitwin"):
                val["prior"] = prior
            if task in ("entry", "stopped", "closed", "win", "splitwin"):
                col = dict(entry=7, stopped=8, closed=9, win=6, splitwin=6)[task]
                val["direct"] = pred["current"][:, col]
                val["next"] = pred["actual"][:, col]
            loss = {k: ((v - target) ** 2).reshape(len(idx), -1).sum(1) for k, v in val.items()}
            for key, p in val.items():
                row = dict(
                    split=split,
                    task=task,
                    model=key,
                    n=len(idx),
                    brier=loss[key].mean(),
                    rate=target.mean() if task != "paths" else np.nan,
                    forecast=p.mean() if task != "paths" else np.nan,
                )
                for base in ["direct", "current", "next", "same_side", "prior"]:
                    if base in val:
                        row.update({base + "_" + k: w for k, w in diff(loss[base] - loss[key]).items()})
                rows.append(row)
        print(split, np.bincount(z), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "radarend.csv", index=False)
    print(df.query("model=='actual' and split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
