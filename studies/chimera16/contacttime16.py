"""Does timing of historical damage improve the conditional time of a first pair?"""

import numpy as np
import pandas as pd
from fallpair16 import labels
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import interval, weights
from timedtrade16 import I, J, LogisticRegression, bins, inputs


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    r, e = np.where(labels(live[:, I] & live[:, J]))
    t = bins(r, e)
    x = inputs(h)[r, e]
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -8:].astype("f")
    a, b = I[e], J[e]
    i = np.arange(len(r))
    same = links[i, :, a, b]
    reverse = links[i, :, b, a]
    roles = np.stack([same, reverse, links.sum(2)[i, :, b] - same, links.sum(2)[i, :, a] - reverse], 2)
    assert roles.min() >= 0
    # Redistribute each role's counts proportionally to the observed tempo of all four roles.
    pooled = roles.sum(2, keepdims=True) * roles.sum(1, keepdims=True) / roles.sum((1, 2), keepdims=True).clip(min=1)
    np.testing.assert_allclose(pooled.sum(2), roles.sum(2), atol=1e-6)
    np.testing.assert_allclose(pooled.sum(1), roles.sum(1), atol=1e-6)

    def attach(z):
        return np.column_stack([x, z.sum(1), z[:, -1], z[:, -3:-1].sum(1)])

    rows = []
    use = r < n
    frame = dev.iloc[r[use]]
    w = weights(frame)
    for split in ("maps", "teams"):
        losses = {}
        for key, z in dict(
            assigned=attach(roles), pooled=attach(pooled), counts=np.column_stack([x, roles.sum(1)]), base=x
        ).items():
            p = np.full((len(r), 3), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                test = np.isin(r, te)
                m = LogisticRegression(C=0.5, max_iter=300).fit(z[train], t[train])
                p[test] = m.predict_proba(z[test])
            if key == "base":
                q = np.load(OUT / f"timedtrade-{split}-local.npz")["clock"]
                np.testing.assert_allclose(p[use], q[r[use], e[use]], atol=1e-6)
            losses[key] = ((p[use] - np.eye(3)[t[use]]) ** 2).sum(1)
        loss = losses["assigned"]
        for key in ("base", "counts", "pooled"):
            rows.append(
                dict(
                    split=split,
                    control=key,
                    pairs=len(frame),
                    active=(roles[use].sum((1, 2)) > 0).sum(),
                    changed=np.any(attach(roles)[use] != attach(pooled)[use], axis=1).sum(),
                    brier=w @ loss,
                    reference=w @ losses[key],
                    **interval(frame, w, losses[key] - loss),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "contacttime.csv", index=False)


if __name__ == "__main__":
    main()
