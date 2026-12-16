"""Transfer only a fold-fitted replay indicator's log-odds contribution to the reference."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from compose15 import replace
from scipy.special import expit, logit
from sixscene15 import change
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def fit_offsets(frame, x, extra, t, train, test):
    ix = train[t[train] >= 0]
    wt = round_weights(frame.iloc[ix])
    mu = x[ix].mean(0)
    sd = x[ix].std(0).clip(min=1e-4)
    z = ((x[ix] - mu) / sd).clip(-6, 6)
    scale = extra[ix].std(0).clip(min=0.1)
    design = np.column_stack([z, extra[ix] / scale])
    model = LogisticRegression(C=0.005, max_iter=400).fit(design, t[ix], sample_weight=wt / wt.mean())
    return (extra[test] / scale) @ model.coef_[0, -extra.shape[1] :]


def update(base, shift, key):
    if key == "win":
        return expit(logit(base.clip(1e-7, 1 - 1e-7)) + shift)
    if key == "change":
        return replace(base, expit(logit(change(base).clip(1e-7, 1 - 1e-7)) + shift))
    result = base.copy()
    total = base[:, 0] + base[:, 2]
    result[:, 2] = total * expit(logit((base[:, 2] / total).clip(1e-7, 1 - 1e-7)) + shift)
    result[:, 0] = total - result[:, 2]
    return result


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, labels, m = load_forecasts()
    n = len(dev)
    a = np.load(DEST / "observed_local.npy")
    z = a[..., 0].reshape(len(d), 17, 2, 5).sum(3)
    age = np.load(DEST / "clock_local.npy")[:, 0]
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks[k] for k in ("state", "phase", "route", "economy", "motion")] + [age])
    w = weights(dev)
    ref = np.load(DEST / "clockgate-teams-exact-mass.npy")
    live = h[:n, :, :, 5] > 0
    stable = (live == live[:, [-1]]).all((1, 2))
    current = z[:, -1]
    features = {
        "now": current,
        "lag": z[:, -3],
        "recent": np.column_stack([current, z[:, -5:-1].mean(1)]),
        "shared": current.sum(1, keepdims=True),
    }
    rows = []
    for split in ("teams", "maps"):
        folds = []
        for fold in range(8):
            tr, te = partition(d, fold)
            if split == "teams":
                folds.append((tr, te))
            else:
                for name in sorted(d.iloc[te]["map"].unique()):
                    folds.append((tr[d.iloc[tr]["map"].to_numpy() != name], te[d.iloc[te]["map"].to_numpy() == name]))
        for k, v in features.items():
            if split == "maps" and k != "now":
                continue
            preds = {}
            for task, target in [
                ("change", np.where(y < 3, y != 1, -1)),
                ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
                ("win", d.win.to_numpy()),
            ]:
                offset = np.full(n, np.nan)
                for tr, te in folds:
                    offset[te] = fit_offsets(d, x, v, target, tr, te)
                assert np.isfinite(offset).all()
                preds[task] = offset
            for task in ("win", "change", "direction", "both"):
                initial = m["candidate"]["win"][:, 1] if task == "win" else ref
                for factor in (0.5, 1):
                    q = initial
                    for part in ("change", "direction") if task == "both" else (task,):
                        q = update(q, factor * preds[part], part)
                    if task == "win":
                        baseline = (initial - dev.win.to_numpy()) ** 2
                        loss = (q - dev.win.to_numpy()) ** 2
                    else:
                        np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
                        baseline = ((initial - np.eye(5)[labels]) ** 2).sum(1)
                        loss = ((q - np.eye(5)[labels]) ** 2).sum(1)
                    delta = baseline - loss
                    rows.append(
                        dict(
                            split=split,
                            recipe=k,
                            task=task,
                            scale=factor,
                            reference=w @ baseline,
                            brier=w @ loss,
                            stable_gain=w @ (stable * delta),
                            **interval(dev, w, delta),
                        )
                    )
            print(split, k, flush=True)
    table = pd.DataFrame(rows)
    print(table.query("recipe=='now'").round(6).to_string(index=False))
    table.to_csv(DEST / "markshift.csv", index=False)


if __name__ == "__main__":
    main()
