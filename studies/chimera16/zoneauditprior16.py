"""Audit prior-plant forecasts outside the zone and separate late from imminent plants."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, weights
from plantvalue16 import future_plant


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    known = np.load(OUT / "priorzone-local.npz")["source"][:n] > 0
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[:n, -5:].any((1, 2))
    immediate = np.load(OUT / "objective-labels-local.npy")[:n, :, 0].any(1)
    late = future_plant(d)[:n].astype(bool)
    assert not (immediate & late).any()
    y = immediate | late
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"zonepush-{split}-local.npz")
        np.testing.assert_array_equal(cache["ix"], np.flatnonzero(known))
        for name, use in [
            ("all", known),
            ("outside", known & ~zone),
            ("all_alive", known & (h[:n, -1, :, 5] > 0).all(1)),
        ]:
            frame = dev[use]
            w = weights(frame)
            a, b = [(cache[key][use] - y[use]) ** 2 for key in ("base", "position")]
            diff = a - b
            rows.append(
                dict(
                    split=split,
                    subset=name,
                    windows=use.sum(),
                    early=immediate[use].sum(),
                    late=late[use].sum(),
                    brier=w @ b,
                    reference=w @ a,
                    early_gain=w @ (diff * immediate[use]),
                    late_gain=w @ (diff * late[use]),
                    negative_gain=w @ (diff * ~y[use]),
                    **interval(frame, w, diff),
                )
            )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.gain, table.early_gain + table.late_gain + table.negative_gain)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "zoneauditprior.csv", index=False)


if __name__ == "__main__":
    main()
