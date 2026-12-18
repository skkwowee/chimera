"""Does movement noise near hidden opponents predict winners beyond speed and range?"""

import numpy as np
import pandas as pd
from contactpast16 import builder
from firstrike16 import I, J
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def proximity(h, events):
    view = np.load(OUT / "pastview-local.npz")["possible"][: len(h)]
    hist = h[:, -9:]
    live = hist[..., 5] > 0
    cols = {k: [] for k in ("geometry", "steps", "swap", "outside", "exact")}
    for t in range(5, 9):
        ok = live[:, t, I] & live[:, t, J] & ~view[:, t, I, J] & ~view[:, t, J, I]
        xyz = hist[:, t, :, :3]
        dist = np.linalg.norm(xyz[:, I] - xyz[:, J], axis=-1)
        speed = np.linalg.norm(xyz[:, :, :2] - hist[:, t - 1, :, :2], axis=-1) * 2
        walking = hist[:, t, :, 10] > 0
        event = events[:, t - 1, :, 1]
        step = event[..., 0] > 0
        age = event[:, I, 1, None] / 32
        listener = xyz[:, J] * (1 - age) + hist[:, t - 1, J, :3] * age
        diff = event[:, I, 3:] - listener
        actual = np.linalg.norm(diff, axis=-1)
        radius = event[:, I, 2]
        near = ok & (dist <= 1100)
        # Permute step flags among living emitters, keeping recipient geometry fixed.
        idx = peer_index(live[:, t])
        wrong = np.take_along_axis(step, idx, 1)

        def pool(mask):
            edges = mask.reshape(-1, 2, 5, 5)
            return np.c_[edges.sum((2, 3)) / 5, edges.any(3).sum(2) / 5, edges.any(2).sum(2) / 5]

        cols["geometry"].append(
            np.c_[
                pool(near),
                pool(near & (speed[:, I] >= 140)),
                pool(near & walking[:, I]),
                pool(near & (speed[:, I] < 30)),
                pool(ok & (dist < 550)),
                pool(ok & (dist > 1100) & (dist <= 1650)),
                (step & live[:, t]).reshape(-1, 2, 5).sum(2) / 5,
            ]
        )
        # Keep the same emission and receiver coordinates for real and shuffled flags.
        cols["steps"].append(pool(near & step[:, I]))
        cols["swap"].append(pool(near & wrong[:, I]))
        cols["exact"].append(pool(ok & step[:, I] & (actual <= radius)))
        cols["outside"].append(pool(ok & step[:, I] & (actual > radius) & (actual <= radius + 550)))
    return {k: np.mean(v, axis=0) for k, v in cols.items()}


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    raw = np.load(OUT / "demosound-local.npz")
    event = raw["events"]
    state, full, _ = context(d, h)
    past = builder(h, state, full)["history"]
    cols = proximity(h, event)
    clock = np.load(DEST / "clock_local.npy")[:, 0]
    base = np.c_[past, clock / 40, cols["geometry"]]
    recipes = {"base": base, **{k: np.c_[base, cols[k]] for k in ("steps", "swap", "outside", "exact")}}
    y = d.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full(n, np.nan) for k in recipes}
        for _, _, tr, te in folds(d, split == "maps"):
            for k, x in recipes.items():
                fit = LogisticRegression(C=0.5, max_iter=400).fit(x[tr], y[tr])
                pred[k][te] = fit.decision_function(x[te])
        inc = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        for ref, key in [
            ("base", "steps"),
            ("swap", "steps"),
            ("outside", "exact"),
            ("base", "exact"),
            ("steps", "exact"),
        ]:
            for mode, a, b in [
                ("direct", expit(pred[ref]), expit(pred[key])),
                ("adjusted", inc, expit(logit(inc.clip(1e-7, 1 - 1e-7)) + pred[key] - pred[ref])),
            ]:
                err1, err2 = (a - y[:n]) ** 2, (b - y[:n]) ** 2
                rows.append(
                    dict(
                        split=split,
                        control=ref,
                        model=key,
                        mode=mode,
                        reference=w @ err1,
                        brier=w @ err2,
                        ece=score(b, y[:n], w)["ece"],
                        **interval(dev, w, err1 - err2),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stealth.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
