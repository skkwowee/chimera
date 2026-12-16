"""A stronger rival movement baseline using observed motion, same-side order invariant."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def geometry(h):
    p = h[:, -1, :, :3]
    side = np.arange(10) // 5
    valid = (h[:, -1, None, :, 5] > 0) & (side[:, None] != side[None])

    def dist(z):
        return np.where(valid, np.linalg.norm(p[:, :, None] - z[:, None], axis=-1), 10000)

    before = dist(p)
    channels = [np.sort(before, -1)[:, :, :3], (before <= 750).sum(-1, keepdims=True)]
    for seconds in (1, 4):
        old = h[:, -1 - 2 * seconds, :, :3]
        velocity = (p - old) / seconds
        prior = dist(old)
        projected = dist(p + 5 * velocity)
        possible = np.where(valid & (before - projected >= 400), projected, 10000)
        channels.extend(
            [
                np.sort(projected, -1)[:, :, :2],
                possible.min(-1, keepdims=True),
                np.where(before <= 750, projected - before, -10000).max(-1, keepdims=True),
                np.where(before <= 1800, prior - before, -10000).max(-1, keepdims=True),
                np.where(before <= 750, prior - before, 10000).min(-1, keepdims=True),
            ]
        )
    return np.concatenate(channels, -1)


def trees(x, t, tr, te, w):
    valid = t[tr] >= 0
    row, col = np.nonzero(valid)
    z = tr[row]
    wt = w[z] / valid.sum(1)[row]
    model = HistGradientBoostingClassifier(
        max_iter=45, max_leaf_nodes=12, min_samples_leaf=120, l2_regularization=5, early_stopping=False, random_state=15
    )
    model.fit(x[z, col], t[z, col], sample_weight=wt / wt.mean())
    return model.predict_proba(x[te].reshape(-1, x.shape[-1]))[:, 1].reshape(len(te), 10)
