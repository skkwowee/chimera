"""Small-sample sensitivity to which teammate supplies aim on a utility-affected link."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, angles, labels
from history16 import OUT, development, folds, load_forecasts
from perception16 import channels
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    info = channels(h, True)
    smoke = np.load(OUT / "smokeage-local.npz")
    flash = np.load(OUT / "pastview-local.npz")["flash"]
    regain = (flash[:, -1] <= 0) & (flash[:, -3:-1] > 0).any(1)
    late = (smoke["count"] == 1) & (smoke["age"] >= 18 * 64) & info["available"][:, -1] & (flash[:, -1, :, None] <= 0)
    eligible = late | (regain[:, :, None] & info["clear"][:, -1])
    r, e = np.where(eligible[:, I, J])
    i, j = I[e], J[e]
    use = r < n
    valid = live[:, I] & live[:, J]
    y = labels(valid, 320)[r, e]
    dist, aim = angles(h[:, -1])
    old = angles(h[:, -2])[1]
    possible = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    base = np.column_stack(
        [
            late[r, i, j],
            dist[r, i, j] / 1000,
            aim[r, i, j],
            aim[r, j, i],
            old[r, j, i],
            possible[r, j, i],
            h[r, -1, i, 5] / 100,
            h[r, -1, j, 5] / 100,
        ]
    )
    slots = i[:, None] // 5 * 5 + np.arange(5)
    peers = live[r[:, None], slots] & (slots != i[:, None])
    peers[~peers.any(1)] = slots[~peers.any(1)] == i[~peers.any(1), None]
    peer = peer_index(live)
    rng = np.random.default_rng(16)

    def terms(a, b):
        return np.stack([late[r, i, j] * aim[r, a, b], old[r, a, b]], 1)

    variants = dict(base=base, own=np.c_[base, terms(i, j)], cycle=np.c_[base, terms(peer[r, i], j)])
    for k in range(32):
        draw = rng.random((len(d), 10, 5))[r, i]
        a = slots[np.arange(len(r)), np.where(peers, draw, -1).argmax(1)]
        variants[f"draw{k:02d}"] = np.c_[base, terms(a, j)]
    for name, target in (("mean", j), ("wrong", peer[r, j])):
        mean = sum(terms(slots[:, k], target) * peers[:, k, None] for k in range(5)) / peers.sum(1, keepdims=True)
        variants[name] = np.c_[base, mean]
    out = []
    # Fractional ties are split into positive and negative rows in training.
    for split in ("teams", "maps"):
        pred = {name: np.full(len(r), np.nan) for name in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            for name, x in variants.items():
                model = LogisticRegression(C=0.25, tol=1e-8, max_iter=250).fit(
                    np.vstack([x[a], x[a]]), np.repeat([1, 0], len(a)), sample_weight=np.r_[y[a], 1 - y[a]]
                )
                pred[name][b] = model.predict_proba(x[b])[:, 1]
        for name, p in pred.items():
            assert np.isfinite(p[use]).all()
            cost = (p[use] - y[use]) ** 2
            series = dev.series.to_numpy()[r[use]]
            out.append(
                dict(
                    split=split,
                    variant=name,
                    links=use.sum(),
                    windows=np.unique(r[use]).size,
                    first_damage=y[use].sum(),
                    brier=cost.mean(),
                    series_mean=pd.Series(cost).groupby(series).mean().mean(),
                )
            )
    frame = pd.DataFrame(out)
    frame.to_csv(OUT / "faderandom.csv", index=False)
    print(frame[~frame.variant.str.startswith("draw")].to_string(index=False))
    print(frame[frame.variant.str.startswith("draw")].groupby("split").brier.agg(["min", "median", "max"]))


if __name__ == "__main__":
    main()
