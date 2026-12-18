"""Evaluate alternate destinations, responsibility for the bomb and group movement."""

import numpy as np
import pandas as pd
from forkscore16 import build
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from plantvalue16 import future_plant
from sklearn.linear_model import LogisticRegression


def design(d, h, n):
    ix, x = build(d, h)
    site = np.load(OUT / "sitecontrol-local.npz")
    np.testing.assert_array_equal(site["ix"], ix)
    z = site["data"]
    pos = np.arange(len(ix))
    test = ix[ix < n]
    assert np.all(ix[: len(test)] == test)
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    length = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, :, :5, 0]
    near = length[pos, :, -1, c].argmin(1)
    other = h[ix, -1, :5, 5] > 0
    other[pos, c] = False
    approach = (length[:, :, 0] - length[:, :, -1]).clip(-500, 500)
    vote = ((approach[:, 0] - approach[:, 1]) * other).sum(1)
    disagree = np.where(near == 0, vote < -100, vote > 100)
    group = np.where(disagree, 1, 0)
    gap = abs(length[pos, 0, -1, c] - length[pos, 1, -1, c])
    base = np.c_[x["actual"], z[:, 0, 5], np.where(near == 0, vote, -vote) / 500, disagree]
    models = {"base": base}
    for key, k in [("carrier", 0), ("peer", 1), ("attack", 2), ("defense", 3), ("site", 4)]:
        models[key] = np.c_[base, z[:, 0, k]]
    models.update(
        far=np.c_[base, z[:, 1, 0]],
        group=np.c_[base, z[pos, group, 0]],
        both=np.c_[base, z[:, 0, 0], z[:, 1, 0]],
        fronts=np.c_[base, z[:, 0, 2], z[:, 0, 3]],
    )
    return ix, test, models, disagree, gap


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, test, models, disagree, gap = design(d, h, n)
    plant = np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1) | future_plant(d).astype(bool)
    rows = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        ref = np.where(h[:n, -1, 0, 13] > 0, mix["pressure"], mix["pressure_player"])
        for task, y in [("plant", plant), ("winner", d.win.to_numpy())]:
            raw = {k: np.full(len(test), np.nan) for k in models}
            for _, _, tr, te in folds(d, split == "maps"):
                a = np.isin(ix, tr)
                b = np.flatnonzero(np.isin(ix, te))
                if not len(b):
                    continue
                assert not np.intersect1d(tr, te).size
                for k, v in models.items():
                    fit = LogisticRegression(C=0.25, max_iter=400).fit(v[a], y[ix[a]])
                    raw[k][b] = fit.predict_proba(v[b])[:, 1]
            for k, p in raw.items():
                assert np.isfinite(p).all()
                if task == "plant":
                    idx = test
                    prior = raw["base"]
                    pred = p
                else:
                    idx = np.arange(n)
                    prior = ref
                    pred = ref.copy()
                    pred[test] = np.clip(ref[test] + 0.5 * (p - raw["base"]), 0, 1)
                f = dev.iloc[idx]
                w = weights(f)
                loss = (pred - y[idx]) ** 2
                gain = (prior - y[idx]) ** 2 - loss
                subset = gain if task == "plant" else gain[test]

                def average(mask, subset=subset):
                    return np.mean(subset[mask[: len(test)]])

                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=k,
                        windows=len(idx),
                        brier=w @ loss,
                        ece=score(pred, y[idx], w)["ece"],
                        disagree_n=disagree[: len(test)].sum(),
                        disagree_gain=average(disagree),
                        close_n=(gap[: len(test)] < 300).sum(),
                        close_gain=average(gap < 300),
                        **interval(f, w, gain),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "sitecontrolscore.csv", index=False)


if __name__ == "__main__":
    main()
