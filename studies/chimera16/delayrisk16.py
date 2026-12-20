"""Competing timing of incoming firearm damage. All currently hidden live slots."""

import hashlib

import numpy as np
import pandas as pd
from delaypath16 import features
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from pacethreat16 import context
from sklearn.ensemble import HistGradientBoostingClassifier


def data(d, h, repaired=False):
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    i, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[i]
    seen = np.load(OUT / "pastview-local.npz")["possible"][r, -1, :, j]
    keep = ~(seen & (j[:, None] // 5 != np.arange(10) // 5)).any(1)
    r, j = r[keep], j[keep]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, j, 0]
    first = np.where(gun > 0, gun, 999).min(1)
    lab = np.select([first < 32, first <= 128], [1, 2], default=0)
    pose = np.load(OUT / ("poseprior-local.npy" if repaired else "finepose-local.npy"), mmap_mode="r")[r, -9:, j, :2]
    speed = np.linalg.norm(np.diff(pose, axis=1), axis=2) * 8
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -2:, j, 1, 0]
    x = h[r, -1, j]
    motion = np.c_[
        speed[:, -1],
        speed[:, -4:].mean(1),
        speed.mean(1),
        speed.std(1),
        steps,
        x[:, 11],
        j >= 5,
        d.seconds.to_numpy()[r],
    ]
    state = np.c_[context(d, h, r, j)["state"], motion]
    design = dict(move=state, **{k: np.c_[state, v] for k, v in features(d, h, r, j).items()})
    return r, j, lab, design


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x["long"]).tobytes()).hexdigest()


def fit(x, y, a, b):
    model = HistGradientBoostingClassifier(
        max_iter=45,
        max_leaf_nodes=8,
        min_samples_leaf=100,
        learning_rate=0.1,
        l2_regularization=3,
        max_bins=64,
        early_stopping=False,
        random_state=16,
    )
    return model.fit(x[a], y[a]).predict_proba(x[b])


def main(repaired=False):
    tag = "prior" if repaired else ""
    d, h, _, _ = development()
    r, j, lab, design = data(d, h, repaired)
    n = len(load_forecasts()[0])
    count = (r < n).sum()
    assert count == 48153
    dev = d.iloc[r[:count]].reset_index(drop=True)
    w = weights(dev)
    truth = np.eye(3)[lab[:count]]
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full_like(truth, np.nan) for k in design}
        for fold, name, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for key, x in design.items():
                assert np.isnan(pred[key][b]).all()
                pred[key][b] = fit(x, lab, a, b)
            print(split, fold, name, flush=True)
        for p in pred.values():
            np.testing.assert_allclose(p.sum(1), 1)
        np.savez(
            OUT / f"delayrisk{tag}-{split}-local.npz", r=r[:count], j=j[:count], signature=signature(design), **pred
        )
        for target, k in [("early", 1), ("delayed", 2), ("any", 0)]:
            y = truth[:, k] if k else 1 - truth[:, 0]
            for key, ctrl in [("short", "move"), ("long", "move"), ("long", "short"), ("long", "reverse")]:
                p, q = [pred[t][:, k] if k else 1 - pred[t][:, 0] for t in (key, ctrl)]
                loss = (y - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=target,
                        model=key,
                        control=ctrl,
                        events=y.sum(),
                        rate=w @ y,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(dev, w, (y - q) ** 2 - loss),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"delayrisk{tag}.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
