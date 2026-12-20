"""Side-specific formation summaries from current survivors and their prior positions.

T then CT, six columns per side. Mean and SD of horizontal teammate gaps,
longitudinal span along the formation's longest horizontal axis, height
range, signed mean gap growth, and mean relative horizontal displacement.
The longest pair defines the axis and its length is the projected span.
Displacements compare cutoff to one second earlier using the same players.
All features are zero for sides without a pair. Health only defines presence.
"""

import numpy as np


def features(h):
    """Return an (N,12) matrix without opponent matching or event inputs."""
    n = len(h)
    live = (h[:, -1, :, 5] > 0).reshape(n, 2, 5)
    i, j = np.triu_indices(5, 1)
    valid = live[:, :, i] & live[:, :, j]
    count = valid.sum(2).clip(min=1)

    def relative(t):
        x = h[:, t, :, :3].astype(float).reshape(n, 2, 5, 3)
        return np.where(valid[..., None], x[:, :, i] - x[:, :, j], 0.0)

    now = relative(-1)
    old = relative(-3)

    def horizontal(x):
        return np.linalg.norm(x[..., :2], axis=-1)

    gap = horizontal(now)
    mean = gap.sum(2) / count
    spread = np.sqrt((((gap - mean[..., None]) ** 2) * valid).sum(2) / count)
    depth = gap.max(2)
    height = np.abs(now[..., 2]).max(2)
    growth = (gap - horizontal(old)).sum(2) / count
    movement = horizontal(now - old).sum(2) / count
    out = np.stack(
        [mean / 1000, spread / 500, depth / 1500, height / 200, growth / 250, movement / 250], axis=-1
    ).reshape(n, 12)
    assert np.isfinite(out).all()
    return out


if __name__ == "__main__":
    from history16 import development

    h = development()[1]
    x = features(h)
    assert x.shape == (len(h), 12)
    solo = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2) < 2
    assert not x.reshape(-1, 2, 6)[solo].any()
    np.testing.assert_allclose(features(h[:, :, np.r_[4:-1:-1, 9:4:-1]]), x, atol=1e-10)
    a = np.zeros((1, 3, 10, 6))
    a[:, :, :2, 5] = 100
    a[:, -1, 0, :3] = [300, 400, 100]
    np.testing.assert_allclose(features(a)[0, :6], [0.5, 0, 1 / 3, 0.5, 2, 2])
    print(x.shape, solo.sum(), x.mean(0).round(3))
