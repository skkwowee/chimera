"""Test residual first-hit probability among initially hidden opponents."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, labels
from history16 import OUT, development, load_forecasts
from order16 import interval, weights
from social16 import peer_index


def main():
    dev, _, _ = load_forecasts()
    n = len(dev)
    _, h, _, _ = development()
    live = h[:, -1, :, 5] > 0
    target = labels(live[:, I] & live[:, J], 320)[:n, :50]
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n]
    side = np.arange(10) // 5
    mask = live[:n, :, None] & live[:n, None, :] & (side[:, None] != side) & ~seen[:, -2:].any(1)
    perm = peer_index(mask.reshape(-1, 10)).reshape(mask.shape)
    assert np.take_along_axis(mask, perm, 2)[mask].all()
    own = seen[:, :-2].any(1)
    team = ((seen & live[:n, None, :, None] & (side[:, None] != side))[:, :-2].any(1)).sum(1)
    w = weights(dev)
    rows = []
    for name, z in (
        ("any", own),
        ("recent", seen[:, 4:7].any(1)),
        ("older", seen[:, :4].any(1) & ~seen[:, 4:7].any(1)),
        ("teammate_only", (team[:, None, :] > 0) & ~own),
    ):
        actual = mask & z
        moved = np.take_along_axis(actual, perm, 2)
        np.testing.assert_array_equal(actual.sum(2), moved.sum(2))
        # Uniform average across all eligible targets for the same viewer.
        pooled = mask * actual.sum(2, keepdims=True) / mask.sum(2, keepdims=True).clip(min=1)
        a = actual[:, I, J]
        for control, b in (("rotated", moved[:, I, J]), ("uniform", pooled[:, I, J])):
            delta = a.astype(float) - b
            np.testing.assert_allclose(delta.reshape(n, 10, 5).sum(2), 0, atol=1e-12)
            observed = (target * delta).sum(1)
            for split in ("teams", "maps"):
                p = np.load(OUT / f"firepool-{split}-local.npz")["joint"][:, :50]
                expected = (p * delta).sum(1)
                rows.append(
                    dict(
                        split=split,
                        history=name,
                        control=control,
                        links=a.sum(),
                        windows=a.any(1).sum(),
                        observed_mass=(a * target).sum(),
                        control_mass=(b * target).sum(),
                        observed_gap=w @ observed,
                        expected_gap=w @ expected,
                        **interval(dev, w, observed - expected),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.observed_gap - t.expected_gap, t.gain)
    print(t[t.split == "maps"].to_string(index=False))
    t.to_csv(OUT / "hiddenlink.csv", index=False)


if __name__ == "__main__":
    main()
