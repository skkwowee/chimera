"""Conditional diagnosis only. Given a unique hit, which ally hits back by cutoff +5s?"""

import numpy as np
import pandas as pd
from convert16 import I, J, interval, outcomes, weights
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from perception16 import channels, peer_index
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    x = h[:, -1]
    live = x[..., 5] > 0
    mass, _ = outcomes(live[:, I] & live[:, J], 320)
    row, edge = np.where(mass == 1)
    a, b = I[edge], J[edge]
    ids = np.arange(10)
    candidates = live[row] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])
    multi = candidates.sum(1) >= 2
    row, a, b, candidates = [u[multi] for u in (row, a, b, candidates)]
    g, c = np.where(candidates)
    r, i, j = row[g], a[g], b[g]
    alt = peer_index(candidates)[g, c]
    assert (alt != c).all()
    data = np.load(OUT / "outcomes-local.npz")
    hit = data["damage"]
    reply = hit[r, c, i]
    when = data["when"][r, c]
    y = (reply > hit[r, i, j]) & ((when == 0) | (when >= reply))
    dist, aim = angles(x)
    old = angles(h[:, -2])[1]
    info = channels(h, True)
    seen = info["unimpaired"]
    base = np.stack(
        [np.exp(-dist[r, k, l] / 1000) for k, l in ((i, j), (i, c), (j, c))]
        + [x[r, k, f] / s for k in (i, j, c) for f, s in ((5, 100), (7, 5000))]
        + [aim[r, c, i], aim[r, i, c], old[r, c, i], aim[r, i, j], aim[r, j, i], candidates.sum(1)[g]],
        1,
    )

    def view(k):
        return np.stack(
            [seen[r, t, u, v] for t in (0, 1) for u, v in ((k, i), (i, k), (k, j))]
            + [info["flash"][r, 1, k].clip(0, 2), info["smoke"][r, 1, k, i], aim[r, k, i] * seen[r, 1, k, i]],
            1,
        )

    keep = row < n
    test = r < n
    frame = dev.iloc[row[keep]].reset_index(drop=True)
    w = weights(frame)
    assert np.array_equal(row[keep], row[: len(frame)])
    rows = []
    for split in ("teams", "maps"):
        loss = {}
        for key, z in (("geometry", base), ("rotated", np.c_[base, view(alt)]), ("matched", np.c_[base, view(c)])):
            p = np.full(len(r), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                ev = np.isin(r, te)
                assert not (train & ev).any()
                model = LogisticRegression(C=0.3, max_iter=300).fit(z[train], y[train])
                p[ev] = model.predict_proba(z[ev])[:, 1]
            assert np.isfinite(p[test]).all()
            loss[key] = np.bincount(g[test], weights=(p[test] - y[test]) ** 2) / candidates[keep].sum(1)
            if key == "matched":
                pooled = np.bincount(g[test], weights=p[test]) / candidates[keep].sum(1)
                loss["equal_share"] = np.bincount(g[test], weights=(pooled[g[test]] - y[test]) ** 2) / candidates[
                    keep
                ].sum(1)
        for ref in ("equal_share", "geometry", "rotated"):
            u, v = loss[ref], loss["matched"]
            rows.append(
                dict(
                    split=split,
                    control=ref,
                    windows=len(frame),
                    candidates=test.sum(),
                    replies=y[test].sum(),
                    reference=w @ u,
                    brier=w @ v,
                    **interval(frame, w, u - v),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "responder.csv", index=False)


if __name__ == "__main__":
    main()
