"""Check historical inventory alignment and objective label coverage independently."""

import numpy as np
from history16 import OUT, development, load_forecasts, windows
from value16 import future


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    goals = np.load(OUT / "objective-labels-local.npy")
    assert ((goals >= 0) & (goals <= 320)).all()
    nxt = future(windows(d, h)[0])[5]
    ix = np.flatnonzero(nxt >= 0)
    np.testing.assert_array_equal(inv[ix, -7:], inv[nxt[ix], :7])
    planted = h[:, -1, 0, 13] > 0
    plant = goals[..., 0].any(1)
    np.testing.assert_array_equal(plant[ix], planted[nxt[ix]] & ~planted[ix])
    assert not (plant & planted).any()
    n = len(dev)
    present = inv[:n, -1, :, 0].any(1)
    print(
        "Preplant, carrier present, carrier after plant",
        sum(~planted[:n]),
        sum(present & ~planted[:n]),
        sum(present & planted[:n]),
    )
    print("Inventory totals", inv[:n, -1].sum((0, 1)))
    print("Plants and defuses", (goals[:n] > 0).sum((0, 1)))
    print("Future planter already carrying", (inv[:n, -1, :, 0] * (goals[:n, :, 0] > 0)).sum())


if __name__ == "__main__":
    main()
