"""Predict who joins a recent damage link using prior route accessibility."""

import numpy as np
import pandas as pd
from firstrike16 import angles
from history16 import DEST, OUT, development, folds, load_forecasts
from reliability16 import score
from sklearn.linear_model import LogisticRegression
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    live = h[:, -1, :, 5] > 0
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:]
    row, source, target = np.where((past[:, -1] > 0) & live[:, :, None] & live[:, None, :])
    ids = np.arange(10)
    eligible = live[row] & (ids // 5 == source[:, None] // 5) & (ids != source[:, None])
    i, c = np.where(eligible & (eligible.sum(1) >= 2)[:, None])
    r, a, b = row[i], source[i], target[i]
    alt = peer_index(eligible)[i, c]
    assert (alt != c).all()
    links = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -1]
    aim = angles(h[:, -1])[1]
    paths = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")
    fields = [
        aim[r, c, b],
        aim[r, b, c],
        links[r, c, b],
        links[r, b, c],
        h[r, -1, c, 5] / 100,
        h[r, -1, b, 5] / 100,
        h[r, -1, c, 7] / 5000,
        past[r, :, c, b].any(1),
        past[r, :, b, c].any(1),
        eligible[i].sum(1),
    ]
    for j in (a, b):
        dist = paths[r, :, c, j, 0]
        fields.extend([np.exp(-dist[:, k] / 700) for k in range(2)])
        fields.append(abs(h[r, -1, c, 2] - h[r, -1, j, 2]).clip(max=400) / 400)
    base = np.column_stack(fields)

    def extra(slot, channel):
        values = []
        for j in (a, b):
            p = paths[r, :, slot, j]
            detour = (p[..., channel] - p[..., 0]) / (p[..., channel] + p[..., 0] + 1)
            values.extend([detour[:, 1], detour[:, 0] - detour[:, 1], p[:, 1, channel + 1]])
        return np.column_stack([base, *values])

    recipes = dict(base=base, undirected=extra(c, 1), directed=extra(c, 3), rotated=extra(alt, 3))
    delay = np.load(OUT / "outcomes-local.npz")["damage"][r, c, b]
    y = ((delay > 0) & (delay <= 128)).astype(float)
    keep = r < len(dev)
    frame = dev.iloc[r[keep]]
    assert (keep.sum(), y[keep].sum()) == (1773, 79)
    w = weights(frame)
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in recipes}
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(r, tr)
            test = np.isin(r, te)
            if not test.any():
                continue
            for key, x in recipes.items():
                pred[key][test] = (
                    LogisticRegression(C=1, max_iter=250).fit(x[train], y[train]).predict_proba(x[test])[:, 1]
                )
        for key, ref in (
            ("undirected", "base"),
            ("directed", "base"),
            ("directed", "undirected"),
            ("directed", "rotated"),
        ):
            p = pred[key][keep]
            old = (pred[ref][keep] - y[keep]) ** 2
            rows.append(
                dict(
                    split=split,
                    recipe=key,
                    control=ref,
                    reference=w @ old,
                    **score(p, y[keep], w),
                    **interval(frame, w, old - (p - y[keep]) ** 2),
                )
            )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(
        t[["split", "recipe", "control", "reference", "brier", "lower", "upper", "improved"]]
        .round(7)
        .to_string(index=False)
    )
    t.to_csv(OUT / "joinfit.csv", index=False)


if __name__ == "__main__":
    main()
