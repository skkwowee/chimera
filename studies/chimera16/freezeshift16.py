"""Stress-test the opening-loadout adjustment against sample mix and phase selection."""

import numpy as np
import pandas as pd
from freezescore16 import composition
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression


def design(d, h):
    state, pre = features(d, h)
    base = state["clock_linear"]
    x = h[:, -1]
    live = x[:, :, 5] > 0
    count = live.reshape(len(d), 2, 5).sum(2)
    gear = (x[:, :, 7] * live).reshape(len(d), 2, 5).sum(2) / count
    equal = count[:, 0] == count[:, 1]
    pistol = d["round"].isin([1, 13]).to_numpy()
    phase = np.c_[equal & (gear.min(1) < 1500), equal & (gear.min(1) >= 4000), count[:, 0] > count[:, 1], pistol]
    buy, weapon, _ = composition(np.load(OUT / "freezebuy-local.npy")[:, 0])
    return pre, pistol, np.c_[base, phase], np.c_[base, phase, buy, weapon]


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    pre, pistol, a, b = design(d, h)
    first = d.groupby(["series", "demo", "round"]).seconds.transform("idxmin").to_numpy() == np.arange(len(d))
    rows = []
    for split in ("teams", "maps"):
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")
        ref = patch["clock"]
        freeze = np.load(OUT / f"freezescore-{split}-local.npz")
        parts = list(folds(d, split == "maps"))
        saved = {}
        for label in ("windows", "round", "series", "scored", "extra", "no_pistol", "first"):
            delta = np.full(n, np.nan)
            delta[~pre[:n]] = 0
            sizes = []
            for _, _, tr, te in parts:
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                if label == "scored":
                    tr = tr[tr < n]
                if label == "extra":
                    tr = tr[tr >= n]
                if label == "no_pistol":
                    tr = tr[~pistol[tr]]
                if label == "first":
                    tr = tr[first[tr]]
                frame = d.iloc[tr]
                sizes.append(frame.drop_duplicates(["series", "demo", "round"]).shape[0])
                sw = None
                if label == "round":
                    sw = 1 / frame.groupby(["series", "demo", "round"]).series.transform("size").to_numpy()
                    sw = sw / sw.mean()
                if label == "series":
                    sw = weights(frame) * len(tr)

                def predict(x, tr=tr, te=te, sw=sw):
                    model = LogisticRegression(C=0.1, max_iter=400).fit(x[tr], y[tr], sample_weight=sw)
                    return model.predict_proba(x[te])[:, 1]

                delta[te] = 0.5 * (predict(b) - predict(a))
            assert np.isfinite(delta).all()
            if label == "windows":
                np.testing.assert_allclose(delta, 0.5 * (freeze["freeze_weapons"] - freeze["both"]), atol=1e-7)
            if label == "no_pistol":
                delta[pistol[:n]] = 0
            saved[label] = delta
            q = (ref + delta).clip(0, 1)
            loss = (q - y[:n]) ** 2
            gain = (ref - y[:n]) ** 2 - loss
            rows.append(
                dict(
                    split=split,
                    training=label,
                    min_rounds=min(sizes),
                    brier=w @ loss,
                    ece=score(q, y[:n], w)["ece"],
                    pistol=w @ (gain * pistol[:n]),
                    first_gain=weights(dev[first[:n]]) @ gain[first[:n]],
                    **interval(dev, w, gain),
                )
            )
        np.savez(OUT / f"freezeshift-{split}-local.npz", **saved)
    pd.DataFrame(rows).to_csv(OUT / "freezeshift.csv", index=False)


if __name__ == "__main__":
    main()
