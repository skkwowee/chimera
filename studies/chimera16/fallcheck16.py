"""Reconstruct ten-player contributions and audit the development winner gain."""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    live = h[: len(dev), -1, :, 5] > 0
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"order-{split}-local.npz")
        z = np.load(OUT / f"fallcredit-{split}-local.npz")
        t = z["terms"]
        players = np.zeros_like(z["players"])
        for k, (i, j) in enumerate(zip(I, J, strict=True)):
            players[:, i] += t[:, k, 0] + t[:, k, 2] / 2
            players[:, j] += t[:, k, 1] + t[:, k, 2] / 2
        np.testing.assert_allclose(players, z["players"], atol=1e-12)
        assert abs(players[~live]).max() < 1e-12
        pred = z["pred"]
        np.testing.assert_allclose(z["base"] + players.sum(1) + z["clipping"], pred, atol=1e-12)
        for key, p in (("inc", old["inc"]), ("order", old["behavior"]), ("counts", z["base"])):
            gain = (p - y) ** 2 - (pred - y) ** 2
            high = abs(pred - p) > 0.01
            rows.append(
                dict(
                    split=split,
                    control=key,
                    reference=w @ ((p - y) ** 2),
                    large=high.sum(),
                    large_gain=w[high] @ gain[high],
                    small_gain=w[~high] @ gain[~high],
                    **score(pred, y, w),
                    **interval(dev, w, gain),
                )
            )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain)
    print(t.to_string(index=False))
    t.to_csv(OUT / "fallcheck.csv", index=False)


if __name__ == "__main__":
    main()
